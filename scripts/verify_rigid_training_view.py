"""Compare ballistic/contact training windows with the full shared backbone."""
import argparse
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=ROOT/'.local/rigid_contact_v21/basic_shapes_authored.npz')
    parser.add_argument('--indices',type=int,nargs='+',default=[181,280,300,330])
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--loader',choices=('rigid','joint'),default='rigid')
    parser.add_argument('--require-nonzero-gradient',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--gpu-memory-gib',type=float,default=12.)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.rigid_contact_data import load_reference,query
    from wp_vbd.general_joint_data import load_reference as load_joint,set_controls,apply_prescribed_input
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd import rigid_contact_solver
    from wp_vbd.gpu_budget import GpuBudget
    budget=GpuBudget(args.device,args.gpu_memory_gib)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    raw=args.checkpoint.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    stored=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');del raw
    config=stored['model_config'] if 'model_config' in stored else stored['config']['model']
    model=MixedSolver(config).to(args.device).train();model.load_state_dict(stored['model'])
    step=stored['step'];del stored
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    scene,states=(load_joint if args.loader=='joint' else load_reference)(args.data,wp,newton,args.device)
    original_init=newton.solvers.SolverVBD.__init__
    @functools.wraps(original_init)
    def forbidden(*unused,**kwargs):raise AssertionError('Complete VBD forbidden in source-state diagnostics')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    original_rows=rigid_contact_solver.rows;active=[0]
    def observe(*values,**options):
        result=original_rows(*values,**options)
        active[0]=max(active[0],int(result['active'].sum()))
        return result
    rigid_contact_solver.rows=observe
    cases=[]
    for index in args.indices:
        model.zero_grad(set_to_none=True);active[0]=0
        current=select(states,slice(index,index+1));objective=current.x.new_zeros(())
        source_speed=float(current.v.norm(dim=-1).max());contacts=0
        for offset in range(2):
            if args.loader=='joint':
                set_controls(scene,states,index+offset)
                current=apply_prescribed_input(scene,current,states,index+offset)
            query(scene,current,wp);contacts=max(contacts,len(scene.candidates.owners))
            current,d=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index+offset,index+offset+1)))
            assert bool(d['accepted'].all()),(index,offset)
            objective=objective+loss(scene,current,select(states,slice(index+offset+1,index+offset+2)))/2
        objective.backward()
        gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
        norm=sum(float(g.double().norm()) for g in gradients)
        if args.require_nonzero_gradient:assert norm>0
        cases.append({'index':index,'source_maximum_speed_m_s':source_speed,'two_step_loss':float(objective.detach()),
                      'contact_candidates':contacts,'actual_normal_loaded_rows':active[0] if args.loader=='rigid' else None,
                      'full_backbone_gradient_norm_sum':norm,'two_steps_accepted':True})
        print(json.dumps(cases[-1]),flush=True)
    budget.observe(force=True)
    report={'status':'RIGID_BALLISTIC_CONTACT_WINDOWS_DIAGNOSED' if args.loader=='rigid' else 'GENERAL_JOINT_FULL_BACKBONE_WINDOWS_DIAGNOSED','device':args.device,'demo':scene.metadata['official_demo'],
            'loader':args.loader,'physical_entity_count':scene.n,
            'effective_trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'gpu_resource_budget':budget.report(),
            'checkpoint_sha256':digest,'checkpoint_step':step,'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
            'cases':cases,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Complete-source two-step windows and actual solver material-row activity. Passive row-count wrapper only; no extra physics proposals or optimizer updates. Ballistic root preservation and useful contact gradients are diagnosed separately.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
