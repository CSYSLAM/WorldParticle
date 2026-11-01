"""Validate readout, slot ownership, empty/omitted outputs and native rollback."""
import functools
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd.official import make_example
from wp_vbd.general_joint_scene import export_model
from wp_vbd.general_joint_runtime import JointExampleSolver
from wp_vbd.mixed_solver import MixedSolver


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu');args=parser.parse_args()
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    calls={'constructor':0,'step':0,'export':0}
    original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*args,**kwargs):calls['constructor']+=1;raise AssertionError('Full VBD forbidden')
    def forbidden_step(*args,**kwargs):calls['step']+=1;raise AssertionError('Full VBD step forbidden')
    def forbidden_export(*args,**kwargs):calls['export']+=1;raise AssertionError('Foreign contact force export forbidden')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step;newton.solvers.SolverVBD._export_contact_forces=forbidden_export
    conveyor,solvers,_=make_example('basic.example_basic_conveyor_forces',reference=False)
    assert conveyor.solver_observables.kinds==frozenset({'contact_f'})
    # A real native asset starts with four penetrating box/plane points.
    builder=newton.ModelBuilder(gravity=(0.,0.,0.));builder.default_shape_cfg.ke=1000.;builder.default_shape_cfg.kd=3.;builder.default_shape_cfg.mu=0.
    body=builder.add_body(xform=wp.transform((0.,0.,.08),wp.quat_identity()))
    builder.add_shape_box(body,hx=.1,hy=.1,hz=.1);builder.add_ground_plane();builder.color();asset=builder.finalize()
    configuration=solvers[0][1];dt=.005
    scene=export_model(asset,configuration,'research.contact_readout',newton,dt,args.device,native_contact_export=True)
    stored=torch.load(ROOT/'checkpoints/shared_joint_contacts_v28/shared_strict.pt',weights_only=True,map_location='cpu')
    network=MixedSolver(stored['config']['model']).to(args.device).eval();network.load_state_dict(stored['model'])
    runtime=JointExampleSolver(network,scene,scene.initial_state(asset,wp),dt,wp,newton,asset)
    contacts=newton.CollisionPipeline(asset).contacts();obs=runtime.observables(contacts=contacts,kinds={'contact_f'})
    start=asset.state();out=asset.state();control=asset.control()
    runtime.step(start,out,control,contacts,dt,observables=obs)
    assert runtime.steps==runtime.contact_exports==1
    c=scene.candidates;value=wp.to_torch(obs.contact_f).clone();expected=torch.zeros_like(value);expected[c.source_slots]=runtime.last_diagnostic['contact_wrench'][0,:,0].float()
    assert torch.equal(value,expected) and bool(value[:,:3].any()) and bool((value[c.source_count:]==0).all())
    assert int(contacts.rigid_contact_count.numpy()[0])==c.source_count and obs.contacts is contacts
    assert np.array_equal(contacts.rigid_contact_shape0.numpy()[:c.source_count],runtime.oracle.contacts.rigid_contact_shape0.numpy()[:c.source_count])
    baseline_q=out.body_q.numpy().copy();baseline_v=out.body_qd.numpy().copy()
    # Selecting no output must leave omitted force bytes alone; both runs
    # still solve identical geometry with exactly the same K and alpha work.
    obs.contact_f.fill_(17.);before=obs.contact_f.numpy().copy()
    runtime.step(start,out,control,contacts,dt,observables=obs.select(set()))
    assert np.array_equal(before,obs.contact_f.numpy())
    assert np.array_equal(baseline_q,out.body_q.numpy()) and np.array_equal(baseline_v,out.body_qd.numpy())
    queries=runtime.oracle.queries
    try:runtime.step(start,out,control,runtime.oracle.contacts,dt,observables=obs)
    except ValueError as error:assert 'staging' in str(error)
    else:raise AssertionError('Private staging aliases must be rejected before collision or commit')
    assert runtime.oracle.queries==queries and np.array_equal(before,obs.contact_f.numpy())
    # A rejected step cannot publish states, geometry, layout or force arrays.
    original_motion=runtime.oracle.motion
    def reject(a,b):valid,travel=original_motion(a,b);return torch.zeros_like(valid),travel
    runtime.oracle.motion=reject
    before_geometry={name:getattr(contacts,name).numpy().copy() for name in ('rigid_contact_shape0','rigid_contact_point0','rigid_contact_count','contact_generation')}
    before_history={k:v.clone() for k,v in runtime.history.items()};steps=runtime.steps;exports=runtime.contact_exports
    try:runtime.step(start,out,control,contacts,dt,observables=obs)
    except RuntimeError:pass
    else:raise AssertionError('Expected physical rejection')
    assert runtime.steps==steps and runtime.contact_exports==exports and np.array_equal(before,obs.contact_f.numpy())
    assert np.array_equal(baseline_q,out.body_q.numpy()) and np.array_equal(baseline_v,out.body_qd.numpy())
    assert all(np.array_equal(v,getattr(contacts,k).numpy()) for k,v in before_geometry.items())
    assert all(torch.equal(v,runtime.history[k]) for k,v in before_history.items())
    runtime.oracle.motion=original_motion
    # Capacity errors must be detected before native commit too.
    small=newton.Contacts(rigid_contact_max=1,soft_contact_max=0,device=asset.device)
    small_obs=runtime.observables(contacts=small,kinds={'contact_f'});small_obs.contact_f.fill_(19.)
    try:runtime.step(start,out,control,small,dt,observables=small_obs)
    except ValueError as error:assert 'overflow' in str(error)
    else:raise AssertionError('Expected contact export overflow')
    assert runtime.steps==steps and bool((wp.to_torch(small_obs.contact_f)==19).all())
    # Empty rows clear the requested padding without inventing forces.
    high=asset.state();pose=high.body_q.numpy();pose[:,2]=10.;high.body_q.assign(pose)
    runtime.step(high,out,control,contacts,dt,observables=obs)
    assert int(contacts.rigid_contact_count.numpy()[0])==0 and not bool(wp.to_torch(obs.contact_f).any())
    assert calls=={'constructor':0,'step':0,'export':0}
    report={'status':'PASS','native_conveyor_constructed_without_vbd':True,'actual_final_row_wrenches_match_native_slots_bitexact':True,'requested_padding_and_empty_rows_zero':True,'omitted_fields_unchanged':True,'readout_does_not_change_pose_velocity_or_solver_budget':True,'failure_rolls_back_pose_velocity_winding_steps_geometry_and_forces':True,'native_capacity_overflow_rejected_before_commit':True,'vbd_calls':calls,'new_training_admissions':0,'source_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('official.py','contact_observables.py','rigid_contact_runtime.py','general_joint_runtime.py','rigid_contact_solver.py')},'scope':'Native interface and actual small physical step. Full conveyor behavior, controller history/restart, selected shared training and realtime remain separate gates.'}
    report['device']=args.device
    report['private_staging_alias_rejected_before_query']=True
    directory=ROOT/'reports/contact_observables_v29';directory.mkdir(parents=True,exist_ok=True);(directory/('verification_cuda.json' if args.device.startswith('cuda') else 'verification.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
