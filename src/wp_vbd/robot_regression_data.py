"""Audited prior-model robot recordings for behavioral regression distillation.

These labels are NOT native VBD reference data. No recorded state is read by
the independent demo inference entries. Rebuilds never construct dynamics.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .data import ROOT,State
from . import math3d as so3


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def load_reference(path,wp,newton,device='cpu',*,state_device=None):
    proof=json.loads(Path(path).read_text())
    if proof['schema']!='audited_prior_model_robot_regression_v1':raise ValueError('Explicit behavioral distillation source required')
    recording=Path(proof['recording']);run_path=recording/'run.json';trajectory=recording/'trajectory.npz'
    for name,value in proof['digests'].items():
        if digest(name)!=value:raise ValueError('Regression source changed: '+name)
    run=json.loads(run_path.read_text());audit=json.loads(Path(proof['audit']).read_text())
    from .newton_source import newton_revision
    if (run['status']!='COMPLETE' or audit['status']!='PASS' or
        run['newton_source']['revision']!=newton_revision() or run['mode']!='shared_network_inference' or
        any(run['forbidden_solver_calls'].values()) or run.get('teacher_trajectory_reads',0)):
        raise ValueError('Audited independent same-source model recording required')
    output=ROOT/'.local/robot_regression_assets'/proof['case'];output.mkdir(parents=True,exist_ok=True)
    if proof['case']=='piper':
        from .piper_soft_place_scene import build
        p=run['physical_parameters']
        e=build(wp,newton,asset=run['asset'],output=output,device=device,substeps=run['substeps'],
            friction=p['friction'],material_mu=p['material_mu'],material_lambda=p['material_lambda'])
    elif proof['case']=='w1':
        from .w1_bag_scene import build
        e=build(wp,newton,asset=run['asset'],output=output,device=device,substeps=run['substeps'],
            friction=run['friction'],bag_profile=run['bag_profile'],bag_grip=run['bag_grip'])
    else:raise ValueError('Unsupported audited robot regression source')
    if digest(run['asset'])!=run['asset_sha256']:raise ValueError('Robot asset changed')
    from .surface_joint_scene import export_model
    from .surface_joint_runtime import SurfaceJointCollisionOracle
    configuration=run.get('solver_configuration')
    if configuration is None and proof['case']=='w1':
        # The original W1 recorder omitted this dictionary. Reproduce its
        # pinned runner options by signature inspection, never construction.
        import inspect
        options=dict(iterations=10,integrate_with_external_rigid_solver=False,particle_enable_self_contact=False,
            rigid_joint_linear_ke=1e6,rigid_joint_angular_ke=1e6,rigid_joint_linear_kd=0.,rigid_joint_angular_kd=0.)
        signature=inspect.signature(newton.solvers.SolverVBD).bind(None,**options);signature.apply_defaults()
        configuration={k:v for k,v in signature.arguments.items() if k not in ('model','collision_pipeline')}
    scene=export_model(e.model,configuration,run['scene'],newton,run['physical_dt'],device)
    scene.metadata.update(detection_motion_budget=.012,bounded_motion_forecast_target_only=True,
        joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',articulation_material_motion_modes=True,
        independent_object_motion_modes=True,force_aware_material_anticipation=True,
        compact_numerical_diagnostics=True,repair_native_mimic_roundoff=True,
        surface_tangent_memory=True,surface_tangent_history_capacity=8192,
        mimic_metric_tangent=True,contact_aware_warm_start=proof['case']=='piper',
        training_schema='prior_model_robot_behavioral_distillation_v37',regression_case=proof['case'])
    if proof['case']=='w1':
        scene.metadata.update(joint_tree_extra_columns=8,separate_coarse_ray_step=True,
            soft_tangent_support_scale=run['soft_tangent_support_scale'],rigid_tangent_support_scale=64.,
            repair_metric_ray_roundoff=True,elastic_shape_response=run['elastic_shape_response'])
        scene.periodic_bending=run['periodic_bending']
    else:scene.metadata['soft_tangent_support_scale']=run['physical_parameters']['soft_tangent_support_scale']
    scene.geometry_oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton)
    with np.load(trajectory) as z:
        arrays={k:z[k].copy() for k in ('particle_position','particle_velocity','body_pose','body_velocity','physical_time','motor_target')}
    if not np.allclose(arrays['body_pose'][0],e.state_0.body_q.numpy(),rtol=0,atol=1e-6):
        raise ValueError('Regression initial robot/body pose changed')
    if not np.array_equal(arrays['particle_position'][0],e.state_0.particle_q.numpy()):
        raise ValueError('Regression initial material changed')
    times=arrays['physical_time'];dt=1/60
    if not np.allclose(np.diff(times),dt,rtol=0,atol=1e-10):raise ValueError('Uniform original frame endpoints required')
    count,n=arrays['particle_position'].shape[:2];b=arrays['body_pose'].shape[1]
    take=lambda k:torch.as_tensor(arrays[k],device=device,dtype=torch.float64)
    pose=take('body_pose');rotation=so3.normalize(pose[...,3:])
    x=scene.rest_x[None].expand(count,-1,-1).clone();q=scene.rest_q[None].expand(count,-1,-1).clone()
    v=torch.zeros_like(x);omega=torch.zeros_like(x)
    x[:,:n]=take('particle_position');x[:,n:n+b]=pose[...,:3]+so3.rotate(rotation,scene.body_com[n:n+b])
    q[:,n:n+b]=rotation;v[:,:n]=take('particle_velocity')
    body_v=take('body_velocity');v[:,n:n+b]=body_v[...,:3];omega[:,n:n+b]=body_v[...,3:]
    previous=scene.joint_spec.coordinate_offset[None,:,3].expand(count,-1)
    angle=scene.joint_coordinates(State(x,q,v,omega),previous,jacobian=False).axis[...,3]
    angle=torch.as_tensor(np.unwrap(angle.detach().cpu().numpy(),axis=0),device=device,dtype=x.dtype)
    angle=torch.where(scene.joint_spec.angular_mode==1,angle,0.)
    initialized=torch.ones(count,device=device,dtype=torch.bool);initialized[0]=False
    states=dict(x=x,q=q,v=v,omega=omega,history__pin_x_prev=x[:,scene.fixed_particle_ids].clone(),
        history__pin_initialized=initialized,history__joint_angle_prev=angle,
        input_pin_x=x[:,scene.fixed_particle_ids].clone(),input_force=torch.zeros_like(x),input_torque=torch.zeros_like(x))
    # The recorder stores the command AFTER advancing that frame. Transition
    # j -> j+1 therefore uses command[j+1], not command[j].
    raw=take('motor_target')[1:];indices=scene.joint_spec.target_index
    target=raw[:,indices.clamp_min(0)]*(indices>=0)
    states['input_joint_target']=torch.cat((target,target[-1:]),0)
    states['input_joint_target_rate']=torch.zeros_like(states['input_joint_target'])
    states['input_joint_effort']=torch.zeros_like(states['input_joint_target'])
    scene.metadata.update(regression_frame_dt=dt,regression_source_checkpoint=run['checkpoint_sha256'],
        regression_label_kind='audited_prior_model_behavior_not_native_VBD')
    return scene,{k:t.to(state_device or device) for k,t in states.items()}


def advance(model,row,scene,current,actions,dt,wp,*,learned=True):
    """Three real student substeps to one recorded frame; no label reset."""
    if abs(dt-1/60)>1e-10:raise ValueError('Regression tape requires original frame duration')
    from .multirate_data import advance as step
    phases=[];attempts=[];accepted_steps=0;minimum=dt
    def interval(state,h,depth=0):
        nonlocal accepted_steps,minimum
        proposal,info=step(model,{**row,'loader':'surface'},scene,state.clone(),actions,h,wp,learned=learned)
        accepted=bool(info['accepted'].all())
        phases.extend({'phase':phase.get('phase')} for phase in info['iterations'])
        attempts.append(dict(dt=h,accepted=accepted))
        if accepted:
            accepted_steps+=1;minimum=min(minimum,h)
            return proposal,info
        del proposal,info
        if depth>=1 or h/2<1/600-1e-12:raise RuntimeError('Robot regression reached bounded repair floor')
        midpoint,_=interval(state,h/2,depth+1)
        return interval(midpoint,h/2,depth+1)
    for _ in range(3):current,info=interval(current,dt/3)
    result={**info,'iterations':phases,'regression_physical_substeps':accepted_steps,
        'regression_neural_attempts':len(attempts),'regression_minimum_dt':minimum,'regression_attempts':attempts,
        'regression_label_kind':'prior_model_behavior_not_native_VBD'}
    return current,result
