"""Exercise live joint controls, multi-turn integration, restart and native rollback."""
import copy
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
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.general_joint_scene import export_model
from wp_vbd.general_joint_runtime import JointExampleSolver


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    stored=torch.load(ROOT/'checkpoints/shared_joints_v26/architecture_probe.pt',weights_only=True,map_location='cpu')
    model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    example,solvers,_=make_example('basic.example_basic_joints',reference=False);configuration=solvers[0][1]
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in joint lifecycle verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    scene=export_model(example.model,configuration,'basic.example_basic_joints',newton,example.sim_dt,'cpu')
    solver=JointExampleSolver(model,scene,scene.initial_state(example.model,wp),example.sim_dt,wp,newton,example.model)
    initial=example.state_0;out=example.model.state();solver.step(initial,out,example.control,None,example.sim_dt)
    baseline=out.body_q.numpy().copy();position_target=example.control.joint_target_q.numpy();velocity_target=example.control.joint_target_qd.numpy();effort=example.control.joint_f.numpy()
    ke=example.model.joint_target_ke.numpy();kd=example.model.joint_target_kd.numpy();changes={}
    for label in ('drive_stiffness','pure_drive_damper','joint_effort'):
        next_ke=ke.copy();next_kd=kd.copy();next_target=position_target.copy();next_rate=velocity_target.copy();next_effort=effort.copy()
        if label=='drive_stiffness':next_ke[0]=100.;next_target[0]=np.pi
        elif label=='pure_drive_damper':next_kd[0]=10.;next_rate[0]=2.
        else:next_effort[0]=50.
        example.model.joint_target_ke.assign(next_ke);example.model.joint_target_kd.assign(next_kd)
        example.control.joint_target_q.assign(next_target);example.control.joint_target_qd.assign(next_rate);example.control.joint_f.assign(next_effort)
        solver.step(initial,out,example.control,None,example.sim_dt)
        changes[label]=float(np.max(np.abs(out.body_q.numpy()-baseline)));assert changes[label]>1e-8
    # Failure cannot publish partial poses, velocities, winding or step time.
    saved_q=out.body_q.numpy().copy();saved_v=out.body_qd.numpy().copy();saved_history={k:v.clone() for k,v in solver.history.items()};saved_steps=solver.steps
    original_motion=solver.oracle.motion
    def reject(a,b):
        valid,travel=original_motion(a,b);return torch.zeros_like(valid),travel
    solver.oracle.motion=reject
    try:solver.step(initial,out,example.control,None,example.sim_dt)
    except RuntimeError:pass
    else:raise AssertionError('A rejected proposal must raise before committing native state')
    assert np.array_equal(out.body_q.numpy(),saved_q) and np.array_equal(out.body_qd.numpy(),saved_v)
    assert solver.steps==saved_steps and all(torch.equal(v,solver.history[k]) for k,v in saved_history.items())
    # A freely spinning revolute crosses both pi and a full 2*pi turn.
    builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_link();builder.add_shape_box(body,hx=.1,hy=.1,hz=.1)
    joint=builder.add_joint_revolute(parent=-1,child=body,axis=(0.,0.,1.));builder.add_articulation([joint]);builder.joint_qd[0]=4.
    builder.color();asset=builder.finalize();newton.eval_fk(asset,asset.joint_q,asset.joint_qd,asset)
    dt=.02;scene2=export_model(asset,configuration,'research.multiturn_revolute',newton,dt,'cpu')
    current=asset.state();other=asset.state();control=asset.control()
    newton.eval_fk(asset,asset.joint_q,asset.joint_qd,current)
    spin=JointExampleSolver(model,scene2,scene2.initial_state(asset,wp),dt,wp,newton,asset);restart=None;trace=[]
    for step in range(90):
        current.clear_forces();spin.step(current,other,control,None,dt);current,other=other,current
        trace.append(float(spin.history['joint_angle_prev'][0,0]))
        if step==39:restart=(current.body_q.numpy().copy(),current.body_qd.numpy().copy(),{k:v.clone() for k,v in spin.history.items()},spin.steps)
    assert trace[-1]>2*np.pi+.3 and np.all(np.diff(trace)>0),trace[-1]
    final_q=current.body_q.numpy().copy();final_v=current.body_qd.numpy().copy();final_history={k:v.clone() for k,v in spin.history.items()}
    q,v,h,n=restart;restored_scene=export_model(asset,configuration,'research.multiturn_revolute',newton,dt,'cpu')
    restored=JointExampleSolver(model,restored_scene,restored_scene.initial_state(asset,wp),dt,wp,newton,asset);restored.history=h;restored.steps=n
    current=asset.state();other=asset.state();current.body_q.assign(q);current.body_qd.assign(v)
    for step in range(50):current.clear_forces();restored.step(current,other,control,None,dt);current,other=other,current
    assert np.array_equal(current.body_q.numpy(),final_q) and np.array_equal(current.body_qd.numpy(),final_v)
    assert all(torch.equal(value,restored.history[key]) for key,value in final_history.items())
    asset.gravity.assign(np.asarray([[0.,0.,-9.81]],dtype=np.float32))
    restored.step(current,other,control,None,dt)
    assert float(other.body_q.numpy()[0,2])<float(current.body_q.numpy()[0,2])-1e-8
    asset.body_mass.assign(asset.body_mass.numpy()*2)
    try:restored.step(current,other,control,None,dt)
    except ValueError as error:assert 'body_mass' in str(error)
    else:raise AssertionError('A changed asset mass must not silently use stale inertia/whitening')
    result={'status':'PASS','live_control_pose_changes':changes,'native_pose_velocity_history_and_step_rollback_bitexact':True,'full_turn_physical_steps':90,'full_turn_final_unwrapped_angle_radians':trace[-1],'winding_strictly_increasing':True,'restart_after_40_steps_then_50_steps_bitexact':True,'live_gravity_updates_physics':True,'changed_mass_rejected_before_stale_physics':True,'full_vbd_prediction_calls':0,'new_training_admissions':0,'runtime_sha256':hashlib.sha256((ROOT/'src/wp_vbd/general_joint_runtime.py').read_bytes()).hexdigest(),'scope':'Complete native I/O/control/history lifecycle on basic-joints and a custom one-axis spin. Does not certify mimic, closed chains, all D6 singular paths, all demos or realtime.'}
    path=ROOT/'reports/general_joint_rows_v24/lifecycle.json';path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
