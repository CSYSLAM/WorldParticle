"""Check prescribed-body ownership, traction, winding, restart and rollback."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.general_joint_scene import export_model
from wp_vbd.general_joint_runtime import JointExampleSolver
from wp_vbd.general_joint_export import read_controls
from wp_vbd.rigid_contact_runtime import CollisionOracle
from wp_vbd.mixed_physics import predictor
from wp_vbd import general_joint_system as physics
from wp_vbd.mixed_solver import MixedSolver


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--report',type=Path);args=parser.parse_args()
    report=args.report if args.report else ROOT/'reports/prescribed_motion_v30'/('verification_cuda.json' if args.device.startswith('cuda') else 'verification.json')
    if report.exists():raise FileExistsError(report)
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    configuration={k:p.default for k,p in inspect.signature(newton.solvers.SolverVBD).parameters.items() if k not in ('model','collision_pipeline')}
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in prescribed-motion checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    builder=newton.ModelBuilder();builder.default_shape_cfg.ke=10000.;builder.default_shape_cfg.kd=1.;builder.default_shape_cfg.mu=.5
    plate=builder.add_link(is_kinematic=True,xform=wp.transform((0.,0.,-.05),wp.quat_identity()));builder.add_shape_box(plate,hx=1.,hy=.5,hz=.05)
    joint=builder.add_joint_revolute(parent=-1,child=plate,axis=(0.,0.,1.),parent_xform=wp.transform((0.,0.,-.05),wp.quat_identity()));builder.add_articulation([joint])
    bag=builder.add_link(xform=wp.transform((0.,0.,.09),wp.quat_identity()));builder.add_shape_box(bag,hx=.1,hy=.1,hz=.1);free=builder.add_joint_free(bag);builder.add_articulation([free]);builder.color();asset=builder.finalize()
    newton.eval_fk(asset,asset.joint_q,asset.joint_qd,asset)
    dt=.005;scene=export_model(asset,configuration,'research.prescribed_plate',newton,dt,args.device,prescribed_motion=True)
    assert asset.body_inv_mass.numpy()[plate]>0 and not bool(scene.movable[plate]) and not bool(scene.inverse_inertia[plate].any())
    assert not bool(scene.joint_potential().any()) # all structural rows touch only prescribed/world DOFs
    start=scene.initial_state(asset,wp);history={k:v.clone() for k,v in start.history.items()};history['prescribed_initialized'].fill_(True)
    x=start.x.clone();x[:,plate,0]+=.002;current=State(x,start.q,start.v,start.omega,history)
    scene.joint_controls=read_controls(scene.joint_spec,asset.control());scene.geometry_oracle=CollisionOracle(asset,scene,wp,newton);scene.candidates=scene.geometry_oracle.query(current)
    context=physics.begin(scene,current,scene.candidates,dt);result=physics.rows(scene,current,current,context)
    traction=float(-result['residual'][0,bag,0]);assert traction>1e-5,traction
    reset={k:v.clone() for k,v in history.items()};reset['prescribed_initialized'].fill_(False)
    fresh=State(current.x,current.q,current.v,current.omega,reset);fresh_context=physics.begin(scene,fresh,scene.candidates,dt);zero=physics.rows(scene,fresh,fresh,fresh_context)
    reset_force=float(zero['residual'][0,bag,0])
    # Native narrow-phase anchors are float32; their few-nanometre tangent
    # mismatch produces a tiny baseline force rather than mathematical zero.
    reset_bound=10*torch.finfo(torch.float32).eps*float(result['normal_load'].sum())
    assert abs(reset_force)<reset_bound and abs(reset_force)<1e-6*traction,(reset_force,reset_bound)
    # The exact material merit derivative includes the prescribed past pose.
    scene.use_exact_inertia=True;tx,tq=predictor(scene,current,dt);residual,metric,frozen=physics.system(scene,current,current,tx,tq,context)
    delta=torch.zeros(1,scene.n,6,device=args.device,dtype=torch.float64,requires_grad=True)
    trial=State(current.x+delta[...,:3],so3.multiply(so3.exp(delta[...,3:]),current.q),current.v,current.omega,current.history)
    energy=physics.merit(scene,trial,current,tx,tq,context,frozen).sum();gradient=torch.autograd.grad(energy,delta)[0]*scene.dof
    error=float((gradient-residual).abs().max());assert error<1e-6,error
    stored=torch.load(ROOT/'checkpoints/shared_contact_observables_v29/shared_strict.pt',weights_only=True,map_location=args.device)
    network=MixedSolver(stored['config']['model']).to(args.device).eval();network.load_state_dict(stored['model'])
    initial=scene.initial_state(asset,wp);runtime=JointExampleSolver(network,scene,initial,dt,wp,newton,asset);control=asset.control();native=asset.state();other=asset.state();saved=None
    angles=[]
    def command(state,index):
        pose=state.body_q.numpy();theta=.08*(index+1);pose[plate,3:]=[0.,0.,np.sin(theta/2),np.cos(theta/2)];state.body_q.assign(pose)
        velocity=state.body_qd.numpy();velocity[plate]=[0.,0.,0.,0.,0.,.08/dt];state.body_qd.assign(velocity)
        return pose[plate].copy()
    for index in range(90):
        imposed=command(native,index);native.clear_forces();runtime.step(native,other,control,None,dt);native,other=other,native
        assert np.array_equal(imposed,native.body_q.numpy()[plate])
        angles.append(float(runtime.history['joint_angle_prev'][0,0]))
        if index==39:saved=(native.body_q.numpy().copy(),native.body_qd.numpy().copy(),{k:v.clone() for k,v in runtime.history.items()},runtime.steps)
    assert angles[-1]>2*np.pi+.5 and np.all(np.diff(angles)>0)
    final_q=native.body_q.numpy().copy();final_v=native.body_qd.numpy().copy();final_h={k:v.clone() for k,v in runtime.history.items()}
    scene2=export_model(asset,configuration,'research.prescribed_plate',newton,dt,args.device,prescribed_motion=True)
    restarted=JointExampleSolver(network,scene2,scene2.initial_state(asset,wp),dt,wp,newton,asset)
    q,v,h,steps=saved;native=asset.state();other=asset.state();native.body_q.assign(q);native.body_qd.assign(v);restarted.history=h;restarted.steps=steps
    for index in range(40,90):
        command(native,index);native.clear_forces();restarted.step(native,other,control,None,dt);native,other=other,native
    assert np.array_equal(final_q,native.body_q.numpy()) and np.array_equal(final_v,native.body_qd.numpy())
    assert all(torch.equal(v,restarted.history[k]) for k,v in final_h.items())
    # A command outside the admitted motion envelope must leave native state
    # and every committed history field alone; no hidden smaller retry exists.
    pose=native.body_q.numpy();pose[plate,0]+=1.;native.body_q.assign(pose)
    before=other.body_q.numpy().copy();before_v=other.body_qd.numpy().copy();old_h={k:v.clone() for k,v in restarted.history.items()};old_steps=restarted.steps
    try:restarted.step(native,other,control,None,dt)
    except RuntimeError:pass
    else:raise AssertionError('Oversized prescribed jump must be rejected')
    assert np.array_equal(before,other.body_q.numpy()) and np.array_equal(before_v,other.body_qd.numpy())
    assert old_steps==restarted.steps and all(torch.equal(v,restarted.history[k]) for k,v in old_h.items())
    result={'status':'PASS','device':args.device,'positive_inverse_mass_prescribed_body_has_zero_response':True,'prescribed_only_joint_rows_inactive':True,'previous_pose_induces_positive_traction_N':traction,'reset_baseline_tangential_force_N':reset_force,'float32_geometry_baseline_force_tolerance_N':reset_bound,'material_merit_gradient_max_error':error,'native_prescribed_pose_bitexact':True,'ninety_step_unwrapped_angle_radians':angles[-1],'restart_after_40_plus_50_steps_bitexact':True,'oversized_prescribed_jump_rejects_and_rolls_back_all_history':True,'full_vbd_prediction_calls':0,'new_training_admissions':0,'source_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('prescribed_motion.py','general_joint_scene.py','general_joint_system.py','rigid_contact_system.py','general_joint_runtime.py')},'scope':'Physical ownership, contact/joint history and native lifecycle on a controlled fixture, with identical supplied command sequence on restart. Does not claim the original conveyor or arbitrary controller checkpointing is complete.'}
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
