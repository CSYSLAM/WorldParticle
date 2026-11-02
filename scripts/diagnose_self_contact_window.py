"""Replay an exact source-initialized contact window without optimization."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--steps',type=int,default=2)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--retain-self-iterate',action='store_true')
    parser.add_argument('--implementation-root',type=Path,default=ROOT)
    parser.add_argument('--self-max-rows',type=int)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    if args.self_max_rows is not None and args.self_max_rows<=0:parser.error('Positive complete candidate capacity required')
    sys.path[0]=str(args.implementation_root/'src')
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.mixed_contact_data import apply_pin_input,query
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.data import State
    from wp_vbd import self_contact_system as physics
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,states=load_reference(args.data,wp,newton)
    scene.metadata['self_contact_broad_phase']='kdtree'
    if args.self_max_rows is not None:scene.metadata['self_contact_max_rows']=args.self_max_rows
    scene.geometry_oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden during diagnosis')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    config={**stored['config']['model']}
    if args.retain_self_iterate:config['self_retain_accepted_primal_iterate']=True
    model=MixedSolver(config).eval();model.load_state_dict(stored['model'])
    current=select(states,slice(args.index,args.index+1));rows=[]
    with torch.no_grad():
        for offset in range(args.steps):
            index=args.index+offset
            set_controls(scene,states,index)
            current=apply_pin_input(scene,current,states,index);query(scene,current,wp)
            dt=scene.metadata['dt'];tx,tq=predictor(scene,current,dt,**external_inputs(states,slice(index,index+1)))
            forecast=State(tx,tq,current.v,current.omega)
            motion_ok,travel=scene.geometry_oracle.motion(current,forecast)
            domain=physics.predictor_domain(scene,current,forecast,model.config,dt=dt)
            print(f'predict index={index} candidates={len(scene.candidates.owners)}',flush=True)
            predicted,diagnostic=model(scene,current,dt,**external_inputs(states,slice(index,index+1)))
            iterations=[]
            for item in diagnostic['iterations']:
                selected=torch.tensor(item['selected'][0],dtype=torch.bool)
                iterations.append({**{k:v for k,v in item.items() if k!='selected'},
                    'rejected_mobile':int((~selected&scene.movable.cpu()).sum())})
            row={k:diagnostic.get(k) for k in ('finite','contacts','active_self_rows_by_kind','minimum_contact_normal_physical_separation','active_soft_cloth_self_rows')}
            row.update(index=index,accepted=bool(diagnostic['accepted'].all()),iterations=iterations,
                predictor_motion_ok=bool(motion_ok.all()),predictor_domain_ok=bool(domain.all()),
                maximum_forecast_mobile_travel_m=float(travel[:,scene.movable].max()),
                two_hop_endpoint_loss=float(loss(scene,predicted,select(states,slice(index+1,index+2)))),
                retained_mobile_entities=int(diagnostic.get('retained_accepted_iterate_entities',torch.zeros_like(scene.movable)).sum()))
            tensors={k:getattr(predicted,k) for k in ('x','q','v','omega')}
            tensors.update({'history__'+k:v for k,v in (predicted.history or {}).items()})
            row['output_state_sha256']={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in tensors.items()}
            rows.append(row);print(json.dumps(row),flush=True)
            if not row['accepted']:break
            current=predicted
    result={'status':'SOURCE_WINDOW_DIAGNOSED','checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'start':args.index,'requested_steps':args.steps,
        'all_requested_steps_accepted':len(rows)==args.steps and all(r['accepted'] for r in rows),
        'cases':rows,'self_retention_requested':args.retain_self_iterate,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'implementation_root':str(args.implementation_root.resolve()),
        'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.implementation_root/'src/wp_vbd').glob('*.py')}}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
