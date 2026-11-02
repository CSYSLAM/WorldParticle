"""Real two-step supervised rod/contact gradients with loaded-row evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True);parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--device', default='cpu');parser.add_argument('--indices', type=int, nargs='+', default=[100,400,900,1500])
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_surface_joint_v39/shared_strict.pt')
    parser.add_argument('--force-shaped-material-ports',action='store_true')
    parser.add_argument('--fresh-rod-inputs',action='store_true')
    parser.add_argument('--bundle-release-events',action='store_true')
    parser.add_argument('--dahl-history-features',action='store_true')
    parser.add_argument('--full-backbone',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.rod_contact_data import load_reference,query,apply_prescribed_input
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,loss,external_inputs
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    scene,states=load_reference(args.data,wp,newton,args.device)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in rod/contact predictions')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    checkpoint=args.checkpoint
    stored=torch.load(checkpoint,weights_only=True,map_location=args.device)
    configuration=dict(stored['config']['model'])
    if args.force_shaped_material_ports:configuration['rod_contact_force_ports']=True
    if args.fresh_rod_inputs:configuration['rod_prescribed_fresh_inputs']=True
    if args.bundle_release_events:configuration['rod_prescribed_removal_events']=True
    if args.dahl_history_features:configuration['rod_dahl_history_features']=True
    model=MixedSolver(configuration).to(args.device).eval();model.load_state_dict(stored['model'])
    if args.full_backbone:model.train()
    for name,value in model.named_parameters():value.requires_grad_(name.startswith('protected_response.' if args.full_backbone else 'protected_response.coarse_response.'))
    results=[];failure=None
    try:
        for index in args.indices:
            model.zero_grad(set_to_none=True);current=select(states,slice(index,index+1));objective=current.x.new_zeros(())
            rows=[];history_stress=[];events=[]
            for offset in range(2):
                current=apply_prescribed_input(scene,current,states,index+offset)
                history_stress.append(float(current.history['rod_stress'].detach().abs().max()))
                events.append(int(states['input_geometry_removal_mask'][index+offset].sum()) if 'input_geometry_removal_mask' in states else 0)
                query(scene,current,wp)
                if scene.metadata.get('cross_step_contact_history'):
                    events[-1]=int((scene.candidates.match_index>=0).sum())
                current,diagnostic=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index+offset,index+offset+1)))
                if not bool(diagnostic['accepted'].all()):raise RuntimeError(f'Prediction rejected at {index+offset}')
                objective=objective+loss(scene,current,select(states,slice(index+offset+1,index+offset+2)))/2
                rows.append({key:diagnostic[key] for key in ('active_rigid_contact_rows','rod_rows_with_nonzero_wrench')})
            objective.backward();available=[value.grad for value in model.parameters() if value.requires_grad and value.grad is not None]
            norm=torch.stack([gradient.double().square().sum() for gradient in available]).sum().sqrt()
            nonfinite=sum(int((~torch.isfinite(gradient)).sum()) for gradient in available);finite=nonfinite==0
            results.append({'index':index,'two_step_loss':float(objective.detach()),'shared_head_gradient_norm':float(norm) if finite else None,
                            'nonfinite_gradient_entries':nonfinite,'actual_evaluated_rows':rows,
                            'causal_input_Dahl_stress_max':history_stress,
                            ('matched_rigid_contact_rows' if scene.metadata.get('cross_step_contact_history') else 'explicit_geometry_removals'):events})
            if args.full_backbone:
                results[-1]['backbone_gradient_norms']={prefix:sum(float(value.grad.double().norm()) for name,value in model.named_parameters()
                    if name.startswith('protected_response.'+prefix) and value.grad is not None)
                    for prefix in ('hierarchy.encoder','hierarchy.decoder','hierarchy.material')}
            print(json.dumps(results[-1]),flush=True)
            if not finite or float(norm)<=0:raise RuntimeError('Finite nonzero shared gradient required')
            if args.full_backbone and not all(value>0 for value in results[-1]['backbone_gradient_norms'].values()):
                raise RuntimeError('Nonzero shared encoder/decoder/material gradients required')
    except Exception as error:failure=repr(error)
    report={'status':'PASS' if failure is None else 'FAIL','failure':failure,'device':args.device,'results':results,
            'full_backbone':args.full_backbone,'effective_trainable_parameters':sum(value.numel() for value in model.parameters() if value.requires_grad),
            'effective_model_config':configuration,'cross_step_contact_history':scene.metadata.get('cross_step_contact_history',False),
            'contact_matching_policy':scene.metadata.get('contact_matching_policy'),
            'runtime_model_config_overrides':{**({'rod_contact_force_ports':True} if args.force_shaped_material_ports else {}),
                                             **({'rod_prescribed_fresh_inputs':True} if args.fresh_rod_inputs else {})},
            'explicit_geometry_removal_contract':args.bundle_release_events,'Dahl_history_features':args.dahl_history_features,
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Full authored asset, causal current/past history and actual two-step backpropagation. Row counts are from the already evaluated final constitutive rows. No selected training, complete autonomous task or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    if failure:raise SystemExit(failure)


if __name__ == '__main__':main()
