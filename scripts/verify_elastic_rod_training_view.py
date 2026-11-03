"""Check actual mixed-reference loading, causal prediction and full backward."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--allow-short-probe',action='store_true')
    parser.add_argument('--refresh-self-geometry',action='store_true')
    parser.add_argument('--differentiated-residual',action='store_true')
    parser.add_argument('--allow-definition-mismatch-probe',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import warp as wp
    import newton
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.mixed_experiment import select,loss
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_learning import EMBEDDING
    from wp_vbd.training_window import transfer_window
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No complete VBD in training view')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No complete VBD step in training view')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    load=functools.partial(load_reference,args.data,wp,newton,allow_short_probe=args.allow_short_probe,
                           allow_definition_mismatch_probe=args.allow_definition_mismatch_probe)
    scene,states=load()
    if not 0<=args.start<len(states['x'])-2:raise ValueError('Complete two-hop reference window required')
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    configuration={**stored['config']['model'],'elastic_rod_self_contact':True,
                   'self_contact_refresh_geometry':args.refresh_self_geometry}
    if args.differentiated_residual:configuration['elastic_rod_differentiated_residual_backward']=True
    network=MixedSolver(configuration).eval()
    network.load_state_dict(stored['model'])
    def predict(scene,states,gradient=False,physical_start=None):
        start=args.start if physical_start is None else physical_start
        current=select(states,slice(start,start+1))
        before={k:v.clone() for k,v in current.history.items()};hops=[];objective=0.
        for index in (start,start+1):
            current,diagnostic=step(network,scene,current,states,index,wp)
            if not bool(diagnostic['accepted'].all()):raise RuntimeError('Mixed training window rejected: '+str(index))
            hops.append({k:diagnostic[k] for k in ('active_self_rows_by_kind','active_soft_cloth_self_rows',
                                                  'rod_rows_with_nonzero_wrench','finite_joint_rows_with_nonzero_wrench')})
            if gradient:objective=objective+loss(scene,current,select(states,slice(index+1,index+2)))
        assert all(torch.equal(v,states['history__'+k][start:start+1]) for k,v in before.items())
        return current,hops,objective
    with torch.no_grad():baseline,hops,_=predict(scene,states)
    poisoned={k:v.clone() for k,v in states.items()}
    for name,value in poisoned.items():
        if name in ('x','q','v','omega') or name.startswith('history__'):
            if value.dtype==torch.bool:value[args.start+1:]=~value[args.start+1:]
            else:value[args.start+1:]+=123.
    other,_=load()
    with torch.no_grad():canary,_,_=predict(other,poisoned)
    assert all(torch.equal(getattr(baseline,k),getattr(canary,k)) for k in ('x','q','v','omega'))
    assert all(torch.equal(v,canary.history[k]) for k,v in baseline.history.items())
    backward_scene,_=load()
    window=transfer_window(states,args.start,2,'cpu')
    with torch.no_grad():transferred,_,_=predict(backward_scene,window,physical_start=0)
    assert all(torch.equal(getattr(baseline,k),getattr(transferred,k)) for k in ('x','q','v','omega'))
    assert all(torch.equal(v,transferred.history[k]) for k,v in baseline.history.items())
    backward_scene,_=load()
    predicted,_,objective=predict(backward_scene,window,True,physical_start=0)
    queries=backward_scene.geometry_oracle.queries
    assert torch.isfinite(objective) and float(objective.detach())>0
    objective.backward()
    assert backward_scene.geometry_oracle.queries==queries==2
    grads={name:p.grad for name,p in network.named_parameters() if p.requires_grad and p.grad is not None}
    assert grads and all(bool(torch.isfinite(v).all()) for v in grads.values())
    typed={str(k):float(grads[EMBEDDING][k].norm()) for k in (0,1,2,3,4,7,8,9,10,11,12)}
    legacy_fixture=not bool(scene.metadata.get('asset_definition'))
    if args.start==0 and legacy_fixture:assert all(typed[str(k)]>0 for k in (0,1,4,8,9,10)),typed
    blocks={prefix:sum(float(p.grad.double().norm()) for name,p in network.named_parameters()
        if name.startswith('protected_response.'+prefix) and p.grad is not None)
        for prefix in ('hierarchy.encoder','hierarchy.decoder','hierarchy.material')}
    assert all(value>0 for value in blocks.values()),blocks
    assert sum(p.numel() for p in network.parameters() if p.grad is not None)==46882811
    assert all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items())
    assert calls=={'construct':0,'step':0}
    result={'status':'ACTUAL_ELASTIC_ROD_REFERENCE_FULL_BACKBONE_CPU_PASS','start':args.start,
        'elastic_rod_differentiated_residual_backward':configuration.get('elastic_rod_differentiated_residual_backward',False),
        'self_contact_refresh_geometry':args.refresh_self_geometry,
        'definition_mismatch_probe':scene.metadata['definition_mismatch_probe'],
        'source_self_contact_definition':scene.metadata['source_self_contact_definition'],
        'teacher_substeps':scene.metadata['teacher_substeps'],
        'eligible_normal_course_length':scene.metadata.get('eligible_normal_course_length',
            scene.metadata['teacher_frames']>=300 and scene.metadata['teacher_substeps']*scene.metadata['dt']>=5.),
        'eligible_normal_course':scene.metadata['eligible_normal_course'],
        'two_hop_loss_scaled':float(objective.detach()),'hops':hops,
        'future_pose_velocity_and_history_canary_bitexact':True,'own_queries_per_two_hops':queries,
        'complete_host_window_transfer_prediction_and_history_bitexact':True,
        'backward_geometry_queries':0,'input_accepted_history_unchanged':True,
        'gradient_tensors':len(grads),'parameter_elements_with_grad':sum(p.numel() for p in network.parameters() if p.grad is not None),
        'relation_embedding_gradient_norms':typed,'all_model_weights_unchanged':True,
        'legacy_fixture_gradient_assertion_applied':legacy_fixture and args.start==0,
        'shared_backbone_gradient_norms':blocks,
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'full_vbd_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'module_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Actual qualified reference, independent NN two-hop prediction and full CPU backward. Future teacher labels/history are not prediction inputs. No GPU/Adam preflight, optimizer update, training coverage, complete learned quality or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='module_sha256'},indent=2))


if __name__=='__main__':main()
