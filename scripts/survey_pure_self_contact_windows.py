"""Locate real contact phases in a qualified pure-VBD source trajectory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--indices',type=int,nargs='+',required=True)
    parser.add_argument('--max-rows',type=int,default=1000000)
    parser.add_argument('--responsive-self-only',action='store_true')
    parser.add_argument('--motion-budget',type=float)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    if args.motion_budget is not None and (not math.isfinite(args.motion_budget) or args.motion_budget<=0):parser.error('Finite positive complete motion envelope required')
    import torch
    import warp as wp
    import newton,newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_contact_data import apply_pin_input,query
    from wp_vbd.mixed_experiment import select
    from wp_vbd.training_scope import load_scope
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,states=load_reference(args.data,wp,newton,'cpu')
    assert scene.metadata['official_demo'] in load_scope(ROOT)['target_demos']
    assert not scene.metadata['solver_configuration']['integrate_with_external_rigid_solver']
    scene.metadata.update(self_contact_max_rows=args.max_rows,self_contact_broad_phase='kdtree')
    if args.responsive_self_only:scene.metadata['self_contact_responsive_pairs_only']=True
    if args.motion_budget is not None:scene.metadata['self_contact_motion_budget']=args.motion_budget
    scene.geometry_oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden during source-window survey')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    rows=[]
    for index in args.indices:
        if not 0<=index<len(states['x']):raise ValueError('Source window index out of range')
        begin=time.perf_counter();set_controls(scene,states,index)
        state=apply_pin_input(scene,select(states,slice(index,index+1)),states,index);query(scene,state,wp)
        contacts=scene.candidates;c=contacts.self_contacts
        _,_,distance=c.geometry(state,scene.body_com,jacobian=False)
        stiffness,damping,_=contacts.self_material
        active=(c.margin>0)[None]&(distance<c.margin[None])&((stiffness+damping)>0)[None]
        soft=contacts.soft;_,_,depth=soft.geometry(state,scene.body_com,jacobian=False)
        body=soft.ports.owners[:,0];n=scene.metadata['particle_count'];b=scene.metadata['body_count']
        mobile_body=(body>=n)&(body<n+b)&scene.movable[body]
        participant=(soft.ports.owners>=0)&(soft.ports.weights>0).any(1)
        mobile_particle=((soft.ports.owners<n)&scene.movable[soft.ports.ids]&participant).any(-1)
        row={'index':index,'seconds':time.perf_counter()-begin,'full_self_candidate_rows':len(c.kind),
            'active_self_rows_by_kind':{str(kind):int((active&(c.kind==kind)[None]).sum()) for kind in (9,10)},
            'particle_shape_candidate_rows':len(soft.shape),'active_particle_shape_rows':int((depth>0).sum()),
            'active_dynamic_particle_body_rows':int(((depth>0)&(mobile_body&mobile_particle)[None]).sum()),
            'source_state_self_path_feasible':bool(contacts.self_snapshot.path_feasible(state.x[0,:n]))}
        if scene.metadata.get('prescribed_pose_history'):
            row['active_prescribed_particle_body_rows_by_body']={str(owner-n):int(((depth>0)&(body==owner)[None]&mobile_particle[None]).sum())
                                                               for owner in scene.prescribed_ids.tolist()}
        rows.append(row);print(json.dumps(row),flush=True)
    result={'status':'PURE_VBD_QUALIFIED_SOURCE_CONTACT_PHASE_SURVEY','device':'cpu','demo':scene.metadata['official_demo'],
        'cases':rows,'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'self_motion_budget_m':scene.metadata['self_contact_motion_budget'],'max_rows':args.max_rows,
        'responsive_self_pairs_only':bool(scene.metadata.get('self_contact_responsive_pairs_only',False)),
        'full_vbd_prediction_calls':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Complete geometry-only queries on recorded source states; no learned predictions, backward, resource admission or training coverage. Initial non-contact frames are not treated as contact-learning evidence.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
