"""Label own-input A1 prefixes with explicit same-start native VBD steps."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import time

root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
p=argparse.ArgumentParser();p.add_argument('--prefixes',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--iterations',type=int,default=60)
p.add_argument('--device',default='cuda:0')
p.add_argument('--refinement',type=int,default=4)
p.add_argument('--mimic-final-only',action='store_true',help='Explicit offline native VBD policy: one native mimic projection at the final iteration')
p.add_argument('--mimic-relaxation',type=float,default=1.,help='Explicit offline relaxation of the unchanged Native mimic constraint kernel')
p.add_argument('--skip-invalid',action='store_true',help='Record every rejected native endpoint and retain only endpoints passing the fixed physical audit')
p.add_argument('--first-index',type=int,default=0);p.add_argument('--limit',type=int)
p.add_argument('--query-indices',type=int,nargs='+',help='Explicit hard-query indices for higher-accuracy offline relabeling')
p.add_argument('--diagnostic-only',action='store_true',help='Exclude convergence probes from training; geometric validity alone does not establish solver convergence')
a=p.parse_args()
if a.refinement<1 or a.iterations<1:p.error('Positive reference resolution required')
if not 0<a.mimic_relaxation<=1:p.error('Mimic relaxation must lie in(0,1]')
os.environ['WP_VBD_NEWTON_ROOT']=str(root/'.local/newton_pinned_25298')
from wp_vbd.newton_source import activate_newton_source
activate_newton_source()
from wp_vbd.gpu_ownership import claim_cuda
ownership=claim_cuda(a.device,root)
import numpy as np
import torch
import warp as wp
import newton
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.cached_dynamics import pack_state
from wp_vbd.gpu_budget import GpuBudget

torch.set_num_threads(1);wp.config.kernel_cache_dir=str(root/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
budget=GpuBudget(a.device,12.)
data=torch.load(a.prefixes,map_location='cpu',weights_only=True)
diagnostic_only=a.diagnostic_only or bool(data.get('training_prohibited',False))
assert data['schema']=='own_input_native_label_prefix_v43' and not data['pending_steps']
run=json.loads(Path(data['run']).read_text())
assert run['status']=='COMPLETE' and not run['adaptive_retries']
assert all(v==0 for v in run['forbidden_solver_calls'].values())
assert run['checkpoint_sha256']==data['parent_checkpoint_sha256']
a.output.parent.mkdir(parents=True,exist_ok=True)
if data['case']=='w1':
    from wp_vbd.w1_bag_scene import build
    e=build(wp,newton,asset=run['asset'],output=a.output.parent/'native_w1_asset',device=a.device,
        initialize_controls=False,substeps=3,friction=run['friction'],bag_profile=run['bag_profile'],bag_grip=run['bag_grip'])
    options=dict(iterations=10,integrate_with_external_rigid_solver=False,
        particle_enable_self_contact=False,rigid_joint_linear_ke=1e6,rigid_joint_angular_ke=1e6,
        rigid_joint_linear_kd=0.,rigid_joint_angular_kd=0.)
    signature=inspect.signature(newton.solvers.SolverVBD).bind(None,**options);signature.apply_defaults()
    run['solver_configuration']={k:v for k,v in signature.arguments.items() if k not in ('model','collision_pipeline')}
elif data['case']=='piper':
    from wp_vbd.piper_soft_place_scene import build
    e=build(wp,newton,asset=run['asset'],output=a.output.parent/'native_piper_asset',device=a.device,
            initialize_controls=False,friction=run['physical_parameters']['friction'])
elif data['case']=='franka':
    from wp_vbd.franka_vbd_scene import build
    params=run['physical_parameters']
    e=build(wp,newton,device=a.device,initialize_controls=False,substeps=3,
        material_mu=params['tet_material'][0],material_lambda=params['tet_material'][1],arm_drive_ke=params['arm_drive_ke'],
        grasp_x=params['grasp_x'],grasp_yaw=params['grasp_yaw'],grasp_height=params['grasp_height'],
        grip_open=params['grip_open'],grip_closed=params['grip_closed'])
elif data['case']=='cloth':
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options
    e=build(wp,newton,device=a.device,initialize_controls=False,substeps=3,**recorded_build_options(run))
else:raise ValueError(data['case'])
e.control=e.model.control()
# Model-owned poses and joint angles are the structural rest reference.
# Reconstruct matching FK once; never rebase that reference on a deformed
# accepted dynamics state or write eval_ik into Model.joint_q.
reference=e.model.state()
with np.load(Path(data['run']).parent/'trajectory.npz') as tape:
    initial_target=tape['joint_position'][0] if 'joint_position' in tape else tape['motor_target'][0]
    original_initial_pose=tape['body_pose'][0]
if len(initial_target)!=len(e.model.joint_q):raise ValueError('Initial motor target is not a joint-coordinate reference')
if data['case']=='w1':
    q=e.model.joint_q.numpy().copy();q[:e.robot_coordinates]=initial_target[:e.robot_coordinates];initial_target=q
e.model.joint_q.assign(initial_target)
newton.eval_fk(e.model,e.model.joint_q,e.model.joint_qd,reference)
reference_pose=wp.to_torch(reference.body_q).cpu().numpy()
if not np.allclose(reference_pose[:,:3],original_initial_pose[:,:3],atol=2e-5):
    raise ValueError('Reconstructed source initial FK does not match the recorded model reference')
wp.copy(e.model.body_q,reference.body_q)
rest_body_q=wp.to_torch(e.model.body_q).clone()
rest_joint_q=wp.to_torch(e.model.joint_q).clone()
n,b=e.model.particle_count,e.model.body_count
allowed=inspect.signature(newton.solvers.SolverVBD).parameters
options={k:v for k,v in run['solver_configuration'].items() if k in allowed}
options.update(iterations=a.iterations,integrate_with_external_rigid_solver=False)
if data['case'] in ('cloth','w1'):options['rigid_body_particle_contact_buffer_size']=1024
adaptation=None
if a.mimic_final_only or a.mimic_relaxation!=1.:
    from wp_vbd.reference_mimic_relaxation import ReferenceMimicRelaxation
    adaptation=ReferenceMimicRelaxation(relaxation=a.mimic_relaxation,
        projection_interval=a.iterations if a.mimic_final_only else 1).install()
newton.solvers.SolverFeatherstone.__init__=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Pure VBD labels only'))
began=time.perf_counter()
if a.query_indices is not None:
    if a.first_index or a.limit is not None:raise ValueError('Use either explicit query indices or a contiguous query range')
    if len(set(a.query_indices))!=len(a.query_indices) or min(a.query_indices)<0 or max(a.query_indices)>=len(data['samples']):
        raise ValueError('Relabel indices must be unique original query indices')
    data['samples']=[data['samples'][i] for i in sorted(a.query_indices)]
    data['source_query_indices']=sorted(a.query_indices)
else:data['samples']=data['samples'][a.first_index:None if a.limit is None else a.first_index+a.limit]
audits=[];retained=[]
for index,sample in enumerate(data['samples']):
    frame=sample['frame'];start=frame['start'];com=frame['scene']['values']['body_com']
    q=start['q'][:,n:n+b];origin=start['x'][:,n:n+b]-so3.rotate(q,com[n:n+b])
    pose=torch.cat((origin,q),-1)[0].float().numpy()
    velocity=torch.cat((start['v'][:,n:n+b],start['omega'][:,n:n+b]),-1)[0].float().numpy()
    def restore_start():
        for state in [e.state_0,e.state_1]:
            state.particle_q.assign(start['x'][0,:n].float().numpy());state.particle_qd.assign(start['v'][0,:n].float().numpy())
            state.body_q.assign(pose);state.body_qd.assign(velocity);state.clear_forces()
        assert sample['native_joint_target'] is not None
        e.control.joint_target_q.assign(sample['native_joint_target'].numpy())
    restore_start()
    pipeline=newton.CollisionPipeline(e.model,deterministic=True,enable_rigid_soft_full_surface_contact=True)
    contacts=pipeline.contacts();solver=newton.solvers.SolverVBD(e.model,**options)
    for substep in range(a.refinement):
        e.state_0.clear_forces();e.state_1.clear_forces()
        pipeline.collide(e.state_0,contacts)
        solver.step(e.state_0,e.state_1,e.control,contacts,frame['dt']/a.refinement)
        e.state_0,e.state_1=e.state_1,e.state_0
    wp.synchronize()
    x=start['x'].clone();rotation=start['q'].clone();v=start['v'].clone();omega=start['omega'].clone()
    x[:,:n]=wp.to_torch(e.state_0.particle_q).double().cpu()[None]
    v[:,:n]=wp.to_torch(e.state_0.particle_qd).double().cpu()[None]
    native_pose=wp.to_torch(e.state_0.body_q).double().cpu()[None]
    rotation[:,n:n+b]=so3.normalize(native_pose[...,3:])
    x[:,n:n+b]=native_pose[...,:3]+so3.rotate(rotation[:,n:n+b],com[n:n+b])
    native_velocity=wp.to_torch(e.state_0.body_qd).double().cpu()[None]
    v[:,n:n+b]=native_velocity[...,:3];omega[:,n:n+b]=native_velocity[...,3:]
    target=State(x,rotation,v,omega)
    for field in (x,rotation,v,omega):assert bool(torch.isfinite(field).all())
    tets=frame['scene']['values']['tets'];rest=frame['scene']['values']['rest_x']
    audit=dict(index=index,time=frame['provenance']['time'],maximum_material_speed_m_s=float(v[:,:n].norm(dim=-1).max()),
        maximum_material_step_m=float((x[:,:n]-start['x'][:,:n]).norm(dim=-1).max()))
    # A recovery can legitimately release elastic energy faster than a slow
    # reference trajectory. Use the same 5 m/s bound for displacement over
    # the macro interval; a fixed 10 mm cap alone incorrectly rejects a
    # finite, unstretched 2.5 m/s recovery at dt=1/180 s. The old 10 mm floor
    # and all shape, rigid-speed and self-crossing checks remain in place.
    step_limit=max(.01,5*float(frame['dt']))
    audit.update(material_endpoint_audit_version=2,maximum_material_step_limit_m=step_limit)
    audit['valid']=audit['maximum_material_speed_m_s']<5 and audit['maximum_material_step_m']<step_limit
    # A cloth-only audit can accept an exploding native robot. Such labels
    # corrupt body-relative material targets even if the cloth is finite.
    # These limits describe this slow manipulation reference, not a general
    # upper speed bound for every Newton scene.
    audit.update(rigid_endpoint_audit_version=1,
        maximum_rigid_speed_m_s=float(v[:,n:n+b].norm(dim=-1).max()),
        maximum_rigid_angular_speed_rad_s=float(omega[:,n:n+b].norm(dim=-1).max()),
        maximum_rigid_step_m=float((x[:,n:n+b]-start['x'][:,n:n+b]).norm(dim=-1).max()))
    audit['valid']&=(audit['maximum_rigid_speed_m_s']<5 and
        audit['maximum_rigid_angular_speed_rad_s']<50 and audit['maximum_rigid_step_m']<.02)
    if len(tets):
        determinant=torch.linalg.det((x[:,tets[:,1:]]-x[:,tets[:,:1]]).transpose(-1,-2))
        rest_det=torch.linalg.det((rest[tets[:,1:]]-rest[tets[:,:1]]).transpose(-1,-2))
        ratio=determinant/rest_det
        audit.update(minimum_volume_ratio=float(ratio.min()),maximum_volume_ratio=float(ratio.max()))
        audit['valid']&=audit['minimum_volume_ratio']>.01 and audit['maximum_volume_ratio']<10
    else:
        faces=frame['scene']['values']['triangles'];dm=frame['scene']['values']['tri_Dm']
        f=(x[:,faces[:,1:]]-x[:,faces[:,:1]]).transpose(-1,-2)@dm
        metric=f.transpose(-1,-2)@f;stretch=torch.linalg.eigvalsh(metric).clamp_min(0).sqrt()
        area=torch.linalg.det(metric).clamp_min(0).sqrt()
        audit.update(minimum_triangle_area_ratio=float(area.min()),maximum_principal_stretch=float(stretch.max()))
        audit['valid']&=audit['minimum_triangle_area_ratio']>.25 and audit['maximum_principal_stretch']<1.6
        if options.get('particle_enable_self_contact'):
            from audit_cloth_twist import crossings
            _,depth=crossings(x[0,:n].numpy(),faces.numpy())
            audit['maximum_sampled_self_crossing_depth_m']=depth
            audit['valid']&=depth<=.002
    audits.append(audit)
    if not audit['valid']:
        del solver,contacts,pipeline
        if not a.skip_invalid:raise ValueError('Unusable native endpoint: '+json.dumps(audit))
        print('Rejected native endpoint',json.dumps(audit),flush=True)
        continue
    assert torch.equal(wp.to_torch(e.model.body_q),rest_body_q) and torch.equal(wp.to_torch(e.model.joint_q),rest_joint_q)
    frame['target']=pack_state(target)
    frame['provenance'].update(label_kind='PURE_NATIVE_VBD_SAME_OWN_START',native_iterations=a.iterations,
        native_refinement=a.refinement,
        label_role='same_step_endpoint' if a.refinement==1 else 'refined_flow',
        immutable_consistent_model_reference=True,endpoint_audit=audit)
    retained.append(sample)
    del solver,contacts,pipeline
    budget.observe()
    if (index+1)%8==0:print('Labeled',index+1,'/',len(data['samples']),flush=True)
if not retained:raise ValueError('No usable native endpoints')
data['samples']=retained
data.update(schema='own_input_native_endpoint_v43',native_iterations=a.iterations,native_steps=len(audits)*a.refinement,
            reference_device=a.device,
            reference_refinement=a.refinement,reference_pose_contract='immutable_fk_matching_model_joint_q',
            reference_numerical_adaptation=(
                'explicit_native_mimic_final_iteration' if a.mimic_final_only and a.mimic_relaxation==1. else
                dict(mimic_relaxation=a.mimic_relaxation,projection_interval=a.iterations if a.mimic_final_only else 1)
                if adaptation else None),
            endpoint_audits=audits,rejected_endpoints=sum(not row['valid'] for row in audits),
            diagnostic_only=diagnostic_only,
            label_role='same_step_endpoint' if a.refinement==1 else 'refined_flow',
            valid_for_training=not diagnostic_only and all(s['frame']['provenance']['endpoint_audit']['valid'] for s in retained),
            reference_execution=dict(policy='independent_fresh_solver'),
            native_calls_during_inference=0,label_seconds=time.perf_counter()-began,
            scope='Raw own-state A1 inputs and frozen-parent causal features; labels are independent high-iteration pure VBD from the exact same physical start and command. No optimizer updates.')
from checkpoint_storage import atomic_save
atomic_save(data,a.output)
(a.output.with_suffix('.json')).write_text(json.dumps({k:v for k,v in data.items() if k!='samples'},indent=2)+'\n')
print('Saved',len(data['samples']),'native correction pairs to',a.output,flush=True)
