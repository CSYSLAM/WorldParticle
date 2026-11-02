"""Original mixed rod/joint asset: controls, native restart and rollback."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--contact-activation-ray-step',action='store_true')
    parser.add_argument('--contact-motion-ray-step',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.rod_joint_scene import export_model
    from wp_vbd.rod_joint_runtime import RodJointExampleSolver
    from wp_vbd.rigid_contact_memory import authored_policy
    from wp_vbd import rod_joint_system as physics,math3d as so3
    from wp_vbd.data import State
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in mixed lifecycle verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    example,solvers,_=make_example('cable.example_cable_cross_slide_table',reference=False,preserve_defaults=True)
    asset=example.model;dt=example.sim_dt;cfg=solvers[0][1];policy=authored_policy(example)
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    config=dict(stored['config']['model'])
    if args.contact_activation_ray_step:config['contact_activation_ray_step']=True
    if args.contact_motion_ray_step:config['contact_motion_ray_step']=True
    model=MixedSolver(config).eval();model.load_state_dict(stored['model'])
    assert model.protected_response.width==648
    source_pose=asset.body_q.numpy().copy()
    def runtime(native):
        scene=export_model(asset,cfg,'cable.example_cable_cross_slide_table',newton,dt,'cpu',contact_policy=policy)
        return RodJointExampleSolver(model,scene,native,dt,wp,newton,asset)
    def native_copy(native):
        target=asset.state()
        for name in ('body_q','body_qd','body_f'):getattr(target,name).assign(getattr(native,name).numpy())
        return target
    def equal_native(a,b):
        return all(np.array_equal(getattr(a,k).numpy(),getattr(b,k).numpy()) for k in ('body_q','body_qd','body_f'))
    def equal_history(a,b):return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    def clone_history(runtime):return {k:v.clone() for k,v in runtime.history.items()}
    native=asset.state();first=runtime(native);pins=first.scene.prescribed_ids.cpu().numpy()
    def command(native,index):
        pose=native.body_q.numpy().copy();q=torch.tensor(source_pose[pins,3:],dtype=torch.float64)
        spin=torch.zeros(len(pins),3,dtype=torch.float64);spin[:,2]=index*1e-5*torch.arange(1,len(pins)+1)
        pose[pins,3:]=so3.multiply(so3.exp(spin),q).numpy();native.body_q.assign(pose)
        return pose[pins].copy()
    effort_index=int(first.scene.joint_spec.dof_index[0,0]);assert effort_index>=0
    def controls(effort=.01):
        c=asset.control(clone_variables=True);value=c.joint_f.numpy();value[effort_index]=effort;c.joint_f.assign(value);return c
    fixed_error=0.;loaded=[];saved=None
    for index in range(1,5):
        wanted=command(native,index);target=asset.state();previous=first.history['joint_angle_prev'].clone()
        first.step(native,target,controls(),None,dt)
        fixed_error=max(fixed_error,float(np.abs(target.body_q.numpy()[pins]-wanted).max()))
        value=first.scene.joint_coordinates(first.read(target),previous,jacobian=False).axis[...,3]
        assert torch.equal(first.history['joint_angle_prev'],torch.where(first.scene.joint_spec.angular_mode==1,value,0.))
        loaded.append(first.last_diagnostic['finite_joint_rows_with_nonzero_wrench']);native=target
        if index==2:saved=(native_copy(native),clone_history(first))
    assert fixed_error==0 and all(n>0 for n in loaded)
    restored=runtime(saved[0]);restored.history=saved[1];other=saved[0]
    for index in (3,4):
        command(other,index);target=asset.state();restored.step(other,target,controls(),None,dt);other=target
    assert equal_native(native,other) and equal_history(first.history,restored.history)
    # A finite scalar actuator command is live input. It is not mistaken for
    # an unsupported generalized rod force or rest-material edit.
    baseline_native=asset.state();baseline=runtime(baseline_native);command(baseline_native,1)
    baseline_out=asset.state();baseline.step(baseline_native,baseline_out,controls(0.),None,dt)
    driven_native=asset.state();driven=runtime(driven_native);command(driven_native,1)
    driven_out=asset.state();driven.step(driven_native,driven_out,controls(.01),None,dt)
    effort_effect=float(np.abs(baseline_out.body_q.numpy()-driven_out.body_q.numpy()).max())
    assert effort_effect>0,effort_effect
    h=clone_history(first);before_steps=first.steps;bad=native_copy(native);command(bad,5)
    pose=bad.body_q.numpy();pose[pins[0],0]+=2*first.oracle.motion_budget;bad.body_q.assign(pose)
    untouched=asset.state();saved_out=native_copy(untouched)
    try:first.step(bad,untouched,controls(),None,dt)
    except RuntimeError as error:assert 'rejected' in str(error)
    else:raise AssertionError('Oversized prescribed motion must reject')
    assert first.steps==before_steps and equal_history(first.history,h) and equal_native(untouched,saved_out)
    # The rejected query must not contaminate the next accepted branch,
    # contact cache, rod memory or finite winding.
    retry=native_copy(native);command(retry,5);target=asset.state();first.step(retry,target,controls(),None,dt)
    clean_native=native_copy(native);clean=runtime(clean_native);clean.history=h;command(clean_native,5)
    clean_out=asset.state();clean.step(clean_native,clean_out,controls(),None,dt)
    assert equal_native(target,clean_out) and equal_history(first.history,clean.history)
    invalid_controls=[]
    for kind in ('rest_material','rod_effort'):
        bad_control=controls();joint=int(first.scene.rod.source_joint_ids[0])
        name='joint_target_q' if kind=='rest_material' else 'joint_f'
        start=int(asset.joint_target_q_start.numpy()[joint]) if kind=='rest_material' else int(asset.joint_qd_start.numpy()[joint])
        value=getattr(bad_control,name).numpy();value[start]+=.1;getattr(bad_control,name).assign(value)
        before=clone_history(first);count=first.steps
        try:first.step(target,asset.state(),bad_control,None,dt)
        except ValueError:pass
        else:raise AssertionError(kind)
        assert first.steps==count and equal_history(first.history,before);invalid_controls.append(kind)
    # Same orientation with extra revolutions carries a distinct committed
    # branch. Internal K rounds may change only numerical rod duals.
    current=first.read(target);single=first.scene.joint_spec.angular_mode==1
    hh={k:v.clone() for k,v in current.history.items()}
    turns=torch.where(single[None],torch.full_like(hh['joint_angle_prev'],4*torch.pi),0.)
    hh['joint_angle_prev']+=turns
    branch=State(current.x,current.q,current.v,current.omega,hh)
    first.scene.candidates=first.oracle.query(branch)
    context=physics.begin(first.scene,branch,first.scene.candidates,dt)
    for _ in range(4):physics.update_internal(first.scene,branch,context,physics.rows(first.scene,branch,branch,context))
    assert torch.equal(branch.history['joint_angle_prev'],hh['joint_angle_prev'])
    accepted=torch.ones(1,dtype=torch.bool)
    committed=physics.finish(first.scene,branch,branch,context,accepted)
    expected=first.scene.joint_coordinates(branch,hh['joint_angle_prev'],jacobian=False).axis[...,3]
    assert torch.equal(committed.history['joint_angle_prev'],torch.where(single,expected,0.))
    branch_error=float((committed.history['joint_angle_prev']-current.history['joint_angle_prev']-turns).abs().max())
    assert branch_error<1e-12,branch_error
    result={'status':'AUTHORED_ROD_FINITE_JOINT_NATIVE_LIFECYCLE_CPU_PASS','demo':'cable.example_cable_cross_slide_table',
        'effective_model_config':config,'model_configuration_overrides':{k:v for k,v in config.items() if stored['config']['model'].get(k)!=v},
        'body_count':asset.body_count,'rod_count':len(first.scene.rod.joints),'finite_joint_count':len(first.scene.joint_spec.owners),
        'active_neural_parameters':sum(p.numel() for n,p in model.named_parameters() if n.startswith('protected_response.')),
        'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'native_prescribed_pose_max_error':fixed_error,
        'finite_joint_loaded_rows_per_step':loaded,'restart_2_plus_2_native_and_complete_history_bitexact':True,
        'finite_scalar_effort_native_pose_effect':effort_effect,'rejected_step_output_history_counter_unchanged':True,
        'retry_after_rejected_query_native_and_complete_history_bitexact':True,'rejected_controls':invalid_controls,
        'extra_two_revolution_winding_max_error_rad':branch_error,'four_internal_rounds_leave_committed_angle_unchanged':True,
        'full_vbd_prediction_calls':0,'teacher_trajectory_reads':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Full authored slide geometry and shared648 short native lifecycle with small prescribed commands and a finite effort input. No full rectangular controller trajectory, selected training coverage, material generalization or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()
