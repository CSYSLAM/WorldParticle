"""Continuous pure-VBD teacher with a fixed rest reference and no NN calls.

Read only the asset, initial state and motor schedule of an authored task.
All subsequent labels are independent native dynamics, never parent poses.
"""
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
REFERENCE_IMPLEMENTATION=Path(__file__).read_bytes()
p=argparse.ArgumentParser(description=__doc__)
source_group=p.add_mutually_exclusive_group(required=True)
source_group.add_argument('--source',type=Path)
source_group.add_argument('--authored-cloth',action='store_true',help='Build the cloth asset and motor schedule directly; no source recording or model weights')
source_group.add_argument('--authored-w1-dual', action='store_true',
                          help='Build an independent W1 dual-grasp asset and its authored motor schedule')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--case',choices=('franka','rigid_cloth','piper','cloth','w1','w1_dual'),required=True)
p.add_argument('--iterations',type=int,default=60);p.add_argument('--refinement',type=int,default=4)
p.add_argument('--rigid-contact-buffer',type=int,
               help='Native per-body rigid contact capacity for crowded recovery states')
p.add_argument('--observations-per-frame', type=int, choices=(2, 3), default=3,
               help='Record 120 or 180 Hz endpoints for the same authored 60 Hz controls')
p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
p.add_argument('--start-frame',type=int,default=0,help='Offline native continuation from a recorded state; the asset FK/rest reference always comes from original frame zero')
p.add_argument('--observed-bag-controls', action='store_true',
               help='Run the W1 rim and mouth controller against the native state starting at frame zero')
p.add_argument('--frames',type=int,help='Optional length of the reference/continuation at the source recording rate')
p.add_argument('--self-contact',action=argparse.BooleanOptionalAction,default=None)
p.add_argument('--self-contact-topology-rings',type=int,choices=(1,2,3),
               help='Explicit offline contact exclusion rings; omitted preserves the source solver configuration')
p.add_argument('--release-at',type=float,help='Authored cloth only: open the real finger motor targets after this time')
p.add_argument('--release-duration',type=float,default=.3)
p.add_argument('--fold-profile',choices=('corner','edge'),help='Standalone authored cloth only; default corner')
p.add_argument('--grasp-style',choices=('overhead','flat_press','flat_sweep'),
               help='Standalone authored cloth approach')
p.add_argument('--flat-tool-clearance',type=float,help='Tool target height above the table during flat cloth pickup')
p.add_argument('--overhead-pregrasp-opening-m',type=float,help='Initial overhead opening for standalone cloth')
p.add_argument('--cloth-resolution',type=int,choices=(8,16,24,32),help='Standalone authored cloth only; default16 cells')
p.add_argument('--friction',type=float,help='Friction for a standalone authored task')
p.add_argument('--table-friction',type=float,help='Standalone authored cloth only; defaults to cloth friction')
p.add_argument('--asset',type=Path,help='Robot URDF for a standalone W1 dual grasp')
p.add_argument('--objects',choices=('blocks','cylinder_ball','cylinder_block','box_ball'))
p.add_argument('--style',choices=('overhead','front','side'))
p.add_argument('--soft-lambda',type=float)
p.add_argument('--rigid-size-scale',type=float)
p.add_argument('--soft-size-scale',type=float,nargs=3)
for key in ('membrane_stiffness','bending_stiffness','membrane_damping','bending_damping'):
    p.add_argument('--'+key.replace('_','-'),type=float)
a=p.parse_args()
if a.authored_cloth and (a.case!='cloth' or a.start_frame):p.error('Standalone authored mode is a frame-zero cloth task')
if a.authored_w1_dual and (a.case!='w1_dual' or a.start_frame):
    p.error('Standalone W1 mode is a frame-zero dual-grasp task')
authored = a.authored_cloth or a.authored_w1_dual
if a.observed_bag_controls and (a.case != 'w1' or a.start_frame):
    p.error('Observed bag controls require the W1 bag scene starting from frame zero')
authored_options=(a.fold_profile,a.grasp_style,a.cloth_resolution,a.table_friction,a.flat_tool_clearance,
                  a.overhead_pregrasp_opening_m)
if not a.authored_cloth and any(value is not None for value in authored_options):
    p.error('Cloth geometry options require standalone cloth')
if not authored and a.friction is not None:
    p.error('A source-recording reference preserves the recorded friction')
if not a.authored_w1_dual and any(value is not None for value in
        (a.asset,a.objects,a.style,a.soft_lambda,a.rigid_size_scale,a.soft_size_scale)):
    p.error('W1 payload options require a standalone dual grasp')
if a.flat_tool_clearance is not None and a.grasp_style not in ('flat_press','flat_sweep'):
    p.error('The flat tool clearance requires a flat grasp style')
if any(value is not None and (not math.isfinite(value) or value<0)
       for value in (a.friction,a.table_friction)):
    p.error('Friction must be finite and nonnegative')
if a.release_at is not None and (not a.authored_cloth or a.release_at<2. or a.release_duration<=0
        or a.frames is None or a.frames/60<=a.release_at+a.release_duration+.2):
    p.error('Release requires an authored cloth trajectory with a lifted hold and at least0.2seconds after opening')
if a.start_frame<0 or (a.frames is not None and a.frames<1):p.error('Nonnegative start and positive frame count required')
if a.iterations<1 or a.refinement<1 or a.refinement%2:p.error('Positive iteration budget and even refinement required')
if a.rigid_contact_buffer is not None and a.rigid_contact_buffer<1:p.error('Positive rigid contact capacity required')
os.environ['WP_VBD_NEWTON_ROOT']=str(ROOT/'.local/newton_pinned_25298')
from wp_vbd.newton_source import activate_newton_source
activate_newton_source()
from wp_vbd.gpu_ownership import claim_cuda
owner=claim_cuda(a.device,ROOT)
import numpy as np
import torch
import warp as wp
import newton
from wp_vbd.reference_mimic_relaxation import ReferenceMimicRelaxation
torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
native_stream=wp.get_stream(a.device) if a.device.startswith('cuda') else None
if authored and native_stream is not None:
    # The authored IK uses Torch views of Warp buffers. Give both the
    # same stream, then restore the native stream before graph capture.
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
# Native-only graph capture owns a Warp stream. No Torch CUDA tensor is
# read here, so using a legacy external Torch default stream is unnecessary.
if a.authored_cloth:
    from wp_vbd.newton_source import source_record
    friction=2. if a.friction is None else a.friction
    params=dict(friction=friction,table_contact_friction=friction if a.table_friction is None else a.table_friction,
        cloth_resolution=16 if a.cloth_resolution is None else a.cloth_resolution,rest_shape='flat',
        membrane_stiffness=600.,bending_stiffness=.00005,membrane_damping=.004,bending_damping=.000006,
        cloth_fixed_particles=0,cloth_attachments=0,robot_motor_targets_only=True,table_height_m=.20)
    if a.flat_tool_clearance is not None:
        params['flat_tool_clearance']=a.flat_tool_clearance
    if a.overhead_pregrasp_opening_m is not None:
        params['overhead_pregrasp_opening_m']=a.overhead_pregrasp_opening_m
    options=dict(iterations=a.iterations,integrate_with_external_rigid_solver=False,
        particle_enable_self_contact=True,rigid_joint_linear_ke=1e5,rigid_joint_angular_ke=1e5,
        rigid_joint_linear_kd=0.,rigid_joint_angular_kd=0.,rigid_body_contact_buffer_size=64,
        rigid_body_particle_contact_buffer_size=256,particle_self_contact_margin=.002,
        particle_self_contact_gap=.0015,particle_vertex_contact_buffer_size=64,particle_edge_contact_buffer_size=128)
    signature=inspect.signature(newton.solvers.SolverVBD).bind(None,**options);signature.apply_defaults()
    run=dict(scene='research.franka_cloth_corner',grasp_style=a.grasp_style or 'overhead',fold_profile=a.fold_profile or 'corner',
        robot_asset='franka_emika_panda/fr3_franka_hand.urdf',physical_parameters=params,
        newton_source=source_record(),
        solver_configuration={k:v for k,v in signature.arguments.items() if k not in ('model','collision_pipeline')})
elif a.authored_w1_dual:
    from wp_vbd.newton_source import source_record
    asset=(a.asset or Path.home()/'下载/assets/w1-030/robot.urdf').expanduser().resolve()
    with asset.open('rb') as source:
        asset_sha256=hashlib.file_digest(source,'sha256').hexdigest()
    style=a.style or 'side'
    soft_lambda=(5e5 if style in ('front','side') else 5000.) if a.soft_lambda is None else a.soft_lambda
    run=dict(scene='research.w1_dual_grasp',asset=str(asset),asset_sha256=asset_sha256,newton_source=source_record(),
             style=style,objects=a.objects or 'cylinder_ball',friction=2.5 if a.friction is None else a.friction,
             release=False,soft_lame_lambda=soft_lambda,
             rigid_size_scale=1. if a.rigid_size_scale is None else a.rigid_size_scale,
             soft_size_scale=[1.,1.,1.] if a.soft_size_scale is None else a.soft_size_scale)
else:
    run=json.loads((a.source/'run.json').read_text());params=run.get('physical_parameters',{})
if a.case=='rigid_cloth' and run['scene']!='research.franka_vbd_rigid_cloth':
    p.error('Use an authored Franka rigid-on-cloth recording')
if a.case in ('w1','w1_dual'):
    if a.case=='w1':
        params={k:run[k] for k in ('friction','bag_profile','bag_grip')}
        if run.get('bag_material') is not None:
            params['bag_material'] = run['bag_material']
    else:
        if run['scene']!='research.w1_dual_grasp':p.error('Use an authored W1 dual-grasp motor recording')
        params={k:run[k] for k in ('friction','style','objects','release')}
        params['soft_lambda']=run['soft_lame_lambda']
        for key in ('rigid_size_scale', 'soft_size_scale'):
            if key in run:
                params[key]=run[key]
    run['physical_parameters']=params
    # This recorder originally omitted the constructor dictionary. Rebuild
    # the pinned W1 options by signature binding, without constructing VBD.
    joint_stiffness=run.get('joint_constraint_stiffness',1e6)
    options=dict(iterations=10,integrate_with_external_rigid_solver=False,
        particle_enable_self_contact=False,rigid_joint_linear_ke=joint_stiffness,rigid_joint_angular_ke=joint_stiffness,
        rigid_joint_linear_kd=0.,rigid_joint_angular_kd=0.)
    signature=inspect.signature(newton.solvers.SolverVBD).bind(None,**options);signature.apply_defaults()
    run['solver_configuration']={k:v for k,v in signature.arguments.items() if k not in ('model','collision_pipeline')}
overrides={key:getattr(a,key) for key in ('membrane_stiffness','bending_stiffness','membrane_damping','bending_damping') if getattr(a,key) is not None}
if overrides and a.case!='cloth':p.error('Cloth material overrides apply only to the cloth reference')
params.update(overrides)
if not authored:
    with np.load(a.source/'trajectory.npz') as tape:
        if a.start_frame>=len(tape['physical_time'])-1:p.error('Start frame must leave at least one source interval')
        if not np.allclose(np.diff(tape['physical_time']),1/60,rtol=1e-5,atol=1e-8):p.error('Source must use the authored 60 Hz recording clock')
        initial={k:tape[k][a.start_frame].copy() for k in ('particle_position','particle_velocity','body_pose','body_velocity')}
        original_initial_pose=tape['body_pose'][0].copy()
        targets=tape['motor_target'].copy() if 'motor_target' in tape else tape['joint_target'].copy()
        initial_coordinates=tape['joint_position'][0].copy() if 'joint_position' in tape else targets[0].copy()
        source_start_time=float(tape['physical_time'][a.start_frame])
        available=len(tape['physical_time'])-1-a.start_frame
        frames=available if a.frames is None else a.frames
        if frames>available:p.error('Reference length exceeds source control schedule')
        targets=targets[a.start_frame:a.start_frame+frames+1]
        if a.observed_bag_controls:
            targets[1:] = 0.
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'reference_implementation.py').write_bytes(REFERENCE_IMPLEMENTATION)
if a.case in ('w1','w1_dual'):
    if a.case=='w1_dual':
        from wp_vbd.w1_dual_grasp_scene import build, controller as dual_controller, scene_settings
    else:
        from wp_vbd.w1_bag_scene import build, controller as bag_controller, refresh_bag_feedback
    e=build(wp,newton,asset=run['asset'],output=a.output/'asset',device=a.device,
        initialize_controls=a.observed_bag_controls or a.authored_w1_dual,substeps=3,
        **(dict(track_rim=True, track_mouth=True) if a.observed_bag_controls else {}), **params)
    if a.case == 'w1':
        run['bag_material'] = run['native_bag_material'] = e.bag_material
elif a.case=='piper':
    from wp_vbd.piper_soft_place_scene import build
    e=build(wp,newton,asset=run['asset'],output=a.output/'asset',device=a.device,initialize_controls=False,
        friction=params['friction'],material_mu=params.get('material_mu',5000.),
        material_lambda=params.get('material_lambda',5000.))
elif a.case=='cloth':
    from wp_vbd import franka_cloth_corner_scene
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options
    run['cloth_scene_sha256']=hashlib.sha256(Path(franka_cloth_corner_scene.__file__).read_bytes()).hexdigest()
    e=build(wp,newton,device=a.device,initialize_controls=a.authored_cloth,substeps=3,**recorded_build_options(run))
elif a.case=='rigid_cloth':
    from wp_vbd.franka_reference_data import recorded_rigid_cloth_builder

    build = recorded_rigid_cloth_builder(run, newton)
    e=build(wp,newton,device=a.device,initialize_controls=False,substeps=3,
            arm_drive_ke=params['arm_drive_ke'],grasp_height=params['grasp_height'],
            place_height=params['place_height_m'],grip_open=params['grip_open'],
            grip_closed=params['grip_closed'],friction=params['friction_override'])
else:
    from wp_vbd.franka_vbd_scene import build
    e=build(wp,newton,device=a.device,initialize_controls=False,substeps=3,material_mu=params['tet_material'][0],
        material_lambda=params['tet_material'][1],arm_drive_ke=params['arm_drive_ke'],grasp_x=params['grasp_x'],
        grasp_yaw=params['grasp_yaw'],grasp_height=params['grasp_height'],grip_open=params['grip_open'],grip_closed=params['grip_closed'])
if authored:
    if a.authored_cloth:
        from wp_vbd.franka_cloth_corner_scene import controller
        default_frames=240
    else:
        default_frames=round(scene_settings(e.style)['duration']*60)
    frames=default_frames if a.frames is None else a.frames
    run['authored_duration_s']=frames/60
    source_start_time=0.
    initial={key:getattr(e.state_0,name).numpy().copy() for name,key in
        [('particle_q','particle_position'),('particle_qd','particle_velocity'),('body_q','body_pose'),('body_qd','body_velocity')]}
    original_initial_pose=initial['body_pose'].copy()
    initial_coordinates=e.model.joint_q.numpy().copy()
    targets=[e.control.joint_target_q.numpy().copy()]
    for index in range(frames):
        if a.authored_cloth:
            controller(e,index/60,wp,release_at=a.release_at,release_duration=a.release_duration)
        else:
            dual_controller(e,index*e.frame_dt,wp)
        targets.append(e.control.joint_target_q.numpy().copy())
    targets=np.asarray(targets)
    if a.authored_cloth:
        run.update(corner_id=e.corner_id,grasp_patch_ids=e.patch_ids.tolist())
        params.update(total_cloth_mass_kg=float(e.model.particle_mass.numpy().sum()))
    else:
        run['payload_body_id']=e.payload_id
    if a.release_at is not None:
        run['release_control']=dict(start_time_s=a.release_at,duration_s=a.release_duration,
            closed_motor_target_m=(franka_cloth_corner_scene.FLAT_CLOSED
                if e.grasp_style in franka_cloth_corner_scene.FLAT_GRASPS else franka_cloth_corner_scene.CLOSED),
            open_motor_target_m=.025,arm_schedule_unchanged=True,
            cloth_pins=0,cloth_attachments=0,physical_motor_targets_only=True)
    if native_stream is not None:
        wp.synchronize()
        wp.set_stream(native_stream)
if a.case in ('w1','w1_dual'):
    # The source motor buffer has zero targets for the free cube. These
    # are not the cube's initial world pose; keep its original asset q.
    original_coordinates=e.model.joint_q.numpy().copy()
    original_coordinates[:e.robot_coordinates]=initial_coordinates[:e.robot_coordinates]
    initial_coordinates=original_coordinates
e.model.joint_q.assign(initial_coordinates)
reference=e.model.state();newton.eval_fk(e.model,e.model.joint_q,e.model.joint_qd,reference)
wp.copy(e.model.body_q,reference.body_q)
fixed_body_reference=e.model.body_q.numpy().copy()
fixed_joint_reference=e.model.joint_q.numpy().copy()
if not np.allclose(reference.body_q.numpy()[:,:3],original_initial_pose[:,:3],atol=2e-5):raise ValueError('Source initial FK mismatch')
e.control=e.model.control()
allowed=inspect.signature(newton.solvers.SolverVBD).parameters
options={k:v for k,v in run['solver_configuration'].items() if k in allowed}
options.update(iterations=a.iterations,integrate_with_external_rigid_solver=False,
    rigid_body_particle_contact_buffer_size=1024)
if a.rigid_contact_buffer is not None:
    options['rigid_body_contact_buffer_size']=a.rigid_contact_buffer
if a.case == 'w1':
    self_contact = run.get('self_contact', run.get('self_contact_enabled', False)) if a.self_contact is None else a.self_contact
    run['self_contact'] = self_contact
    options['particle_enable_self_contact'] = self_contact
    if self_contact:
        radii = e.model.particle_radius.numpy()
        if not len(radii) or not np.all(radii == radii[0]) or not radii[0] > 0.:
            raise ValueError('W1 paper self-contact requires one positive material radius')
        radius = float(radii[0])
        options.update(particle_self_contact_margin=2 * radius, particle_self_contact_gap=radius,
                       particle_topological_contact_filter_threshold=2,
                       particle_vertex_contact_buffer_size=64, particle_edge_contact_buffer_size=128)
elif a.self_contact is not None:
    options['particle_enable_self_contact'] = a.self_contact
    if a.self_contact:
        options.update(particle_self_contact_margin=.002,particle_self_contact_gap=.0015,
        particle_vertex_contact_buffer_size=64,particle_edge_contact_buffer_size=128)
if a.self_contact_topology_rings is not None:
    if not options.get('particle_enable_self_contact'):raise ValueError('Contact topology requires enabled self-contact')
    options['particle_topological_contact_filter_threshold']=a.self_contact_topology_rings
adaptation=ReferenceMimicRelaxation(projection_interval=a.iterations).install()
newton.solvers.SolverFeatherstone.__init__=lambda *args,**kw:(_ for _ in ()).throw(AssertionError('Pure VBD only'))
def reset():
    for state in (e.state_0,e.state_1):
        for name,key in [('particle_q','particle_position'),('particle_qd','particle_velocity'),('body_q','body_pose'),('body_qd','body_velocity')]:getattr(state,name).assign(initial[key])
        state.clear_forces()
    if a.observed_bag_controls:
        bag_controller(e, 0., wp)
    else:
        e.control.joint_target_q.assign(targets[1])
def make():
    pipeline=newton.CollisionPipeline(e.model,deterministic=True,enable_rigid_soft_full_surface_contact=True)
    return pipeline,pipeline.contacts(),newton.solvers.SolverVBD(e.model,**options)
reset();pipeline,contacts,solver=make()
observation_hz = 60 * a.observations_per_frame
native_dt = 1 / (observation_hz * a.refinement)
for _ in range(2):
    pipeline.collide(e.state_0,contacts);solver.step(e.state_0,e.state_1,e.control,contacts,native_dt)
    e.state_0,e.state_1=e.state_1,e.state_0
wp.synchronize();del solver,contacts,pipeline
reset();pipeline,contacts,solver=make()
@wp.kernel
def command(source:wp.array2d(dtype=wp.float32),counter:wp.array(dtype=wp.int32),target:wp.array(dtype=wp.float32),
            samples_per_frame:int):
    i=wp.tid();target[i]=source[counter[0]//samples_per_frame+1,i]
@wp.kernel
def bump(counter:wp.array(dtype=wp.int32)):
    counter[0]=counter[0]+1
@wp.kernel
def save_particle(x:wp.array(dtype=wp.vec3),v:wp.array(dtype=wp.vec3),counter:wp.array(dtype=wp.int32),
    positions:wp.array2d(dtype=wp.vec3),velocities:wp.array2d(dtype=wp.vec3)):
    i=wp.tid();positions[counter[0],i]=x[i];velocities[counter[0],i]=v[i]
@wp.kernel
def save_body(x:wp.array(dtype=wp.transform),v:wp.array(dtype=wp.spatial_vector),counter:wp.array(dtype=wp.int32),
    poses:wp.array2d(dtype=wp.transform),velocities:wp.array2d(dtype=wp.spatial_vector)):
    i=wp.tid();poses[counter[0],i]=x[i];velocities[counter[0],i]=v[i]
count=frames*a.observations_per_frame;counter=wp.zeros(1,dtype=wp.int32)
target_buffer=None if a.observed_bag_controls else wp.array(targets.astype(np.float32),dtype=wp.float32)
positions=wp.zeros((count+1,e.model.particle_count),dtype=wp.vec3);velocities=wp.zeros_like(positions)
bodies=wp.zeros((count+1,e.model.body_count),dtype=wp.transform)
body_velocity=wp.zeros((count+1,e.model.body_count),dtype=wp.spatial_vector)
def record():
    wp.launch(save_particle,e.model.particle_count,inputs=[e.state_0.particle_q,e.state_0.particle_qd,counter,positions,velocities])
    wp.launch(save_body,e.model.body_count,inputs=[e.state_0.body_q,e.state_0.body_qd,counter,bodies,body_velocity])
record();wp.load_module(module=sys.modules[__name__],device=a.device);began=time.perf_counter()
# An even refinement keeps the ping-pong buffers on the same side per observation.
if a.refinement%2:raise ValueError('Use an even refinement for repeated frame graph capture')
def frame_step():
    if not a.observed_bag_controls:
        wp.launch(command,len(e.control.joint_target_q),inputs=[target_buffer,counter,e.control.joint_target_q,a.observations_per_frame])
    for macro in range(a.observations_per_frame):
        for micro in range(a.refinement):
            e.state_0.clear_forces();e.state_1.clear_forces();pipeline.collide(e.state_0,contacts)
            solver.step(e.state_0,e.state_1,e.control,contacts,native_dt)
            e.state_0,e.state_1=e.state_1,e.state_0
        wp.launch(bump,1,inputs=[counter]);record()
if a.device.startswith('cuda'):
    with wp.ScopedCapture() as capture:frame_step()
for index in range(frames):
    if a.observed_bag_controls:
        refresh_bag_feedback(e, index / 60)
        bag_controller(e, index / 60, wp)
        targets[index + 1] = e.control.joint_target_q.numpy()
    if a.device.startswith('cuda'):wp.capture_launch(capture.graph)
    else:frame_step()
    if (index+1)%60==0:wp.synchronize();print('native frames',index+1,'/',frames,flush=True)
wp.synchronize()
native_loop_seconds = time.perf_counter() - began
assert counter.numpy()[0]==count
if not np.array_equal(e.model.body_q.numpy(),fixed_body_reference) or not np.array_equal(e.model.joint_q.numpy(),fixed_joint_reference):
    raise ValueError('Native dynamics mutated the immutable asset FK/rest reference')
x=positions.numpy();v=velocities.numpy();pose=bodies.numpy();bv=body_velocity.numpy()
tet=e.model.tet_indices.numpy() if e.model.tet_indices is not None else np.empty((0,4),dtype=np.int32)
audit=dict(finite=bool(np.isfinite(x).all() and np.isfinite(v).all() and np.isfinite(pose).all() and np.isfinite(bv).all()),
    maximum_material_speed_m_s=float(np.linalg.norm(v,axis=-1).max()),
    maximum_material_step_m=float(np.linalg.norm(np.diff(x,axis=0),axis=-1).max()),
    peak_center_lift_m=float(x.mean(1)[:,2].max()-x[0].mean(0)[2]))
audit['valid']=audit['finite'] and audit['maximum_material_speed_m_s']<5
if len(tet):
    p0=e.model.particle_q.numpy()[tet];points=x[:,tet]
    ratio=np.linalg.det(points[:,:,1:]-points[:,:,:1])/np.linalg.det(p0[:,1:]-p0[:,:1])
    audit.update(minimum_volume_ratio=float(ratio.min()),maximum_volume_ratio=float(ratio.max()))
    audit['valid']&=audit['minimum_volume_ratio']>.01 and audit['maximum_volume_ratio']<10
else:
    faces=e.model.tri_indices.numpy()
    material_rest=e.material_rest if hasattr(e,'material_rest') else e.model.particle_q.numpy()
    rest=material_rest[faces].astype(np.float64)
    edge0=rest[:,1:]-rest[:,:1];edge=x[:,faces].astype(np.float64)
    edge=edge[:,:,1:]-edge[:,:,:1]
    normalized=np.linalg.solve(np.linalg.cholesky(edge0@edge0.swapaxes(-1,-2))[None],edge)
    stretch=np.sqrt(np.linalg.eigvalsh(normalized@normalized.swapaxes(-1,-2)).clip(0))
    area=np.linalg.norm(np.cross(edge[:,:,0],edge[:,:,1]),axis=-1)/np.linalg.norm(np.cross(edge0[:,0],edge0[:,1]),axis=-1)[None]
    audit.update(minimum_triangle_area_ratio=float(area.min()),maximum_principal_stretch=float(stretch.max()))
    audit['valid']&=audit['minimum_triangle_area_ratio']>.25 and audit['maximum_principal_stretch']<1.6
np.savez_compressed(a.output/'trajectory.npz',particle_position=x,particle_velocity=v,body_pose=pose,body_velocity=bv,
    physical_time=np.arange(count+1)/observation_hz,faces=e.model.tri_indices.numpy(),tets=tet,particle_rest=x[0],
    particle_material_rest=e.material_rest if a.case=='cloth' else e.model.particle_q.numpy(),
    motor_target=np.concatenate((targets[:1],np.repeat(targets[1:],a.observations_per_frame,axis=0))))
if a.case=='cloth':
    run['cloth_tool_body_index']=next(i for i,label in enumerate(e.model.body_label)
        if label.rsplit('/',1)[-1]=='fr3_link7')
# The source contributes controls and one state, never its neural runtime
# counters. Keep those diagnostics explicitly separate from this VBD run.
source_only=('execution_policy','model_architecture','terminal_velocity_enabled',
    'diagnostic_substep_recording','deterministic_algorithms','substeps',
    'analytic_predictor_rounds','model_unroll','analytic_elastic_postsolve',
    'persistent_self_contact_sides','surface_legacy_scale','surface_residual_contact_mode',
    'adaptive_retries','adaptive_recovery_modes','adaptive_response_rounds',
    'adaptive_min_accepted_dt_s','full_authored_timeline_recorded',
    'minimum_robot_visual_table_clearance_m','material_correction','new_optimizer_updates',
    'frame_timing','neural_device_bridge','neural_precision')
source_diagnostics={key:run[key] for key in source_only if key in run}
run={key:value for key,value in run.items() if key not in source_only}
result={**run,'mode':'continuous_pure_vbd_continuation' if a.start_frame else 'continuous_pure_vbd_teacher',
    'learning_enabled':False,
    'device':a.device,'physics_device':a.device,'source_start_frame':a.start_frame,'source_start_time_s':source_start_time,
    'checkpoint':None,'checkpoint_sha256':None,'checkpoint_step':None,
    'solver_configuration':{**run['solver_configuration'],**options},
    'self_contact_enabled':bool(options['particle_enable_self_contact']),
    'source_motor_schedule':None if authored or a.observed_bag_controls else str(a.source),
    'authored_motor_schedule':authored,'status':'COMPLETE' if audit['valid'] else 'INVALID_NATIVE_TRAJECTORY',
    'physical_dt':1/observation_hz,'frames_completed':count,'frames_requested':count,
    'physical_substeps':count*a.refinement,'physical_seconds':count/observation_hz,'reference_iterations':a.iterations,
    'observation_hz':observation_hz,'control_hz':60,'dynamics_backend':'native_vbd',
    'reference_refinement':a.refinement,'reference_numerical_adaptation':'native_mimic_final_iteration_only',
    'native_dynamics_calls':count*a.refinement,'nn_backbone_calls':0,'optimizer_updates':0,'endpoint_audit':audit,
    'native_loop_seconds':native_loop_seconds,
    'reference_pose_contract':'immutable_fk_matching_model_joint_q','wall_seconds':time.perf_counter()-began,
    'reference_immutable_after_dynamics':True,
    'reference_joint_coordinates':fixed_joint_reference.tolist(),
    'reference_body_pose_sha256':hashlib.sha256(fixed_body_reference.tobytes()).hexdigest(),
    'reference_implementation_sha256':hashlib.sha256(REFERENCE_IMPLEMENTATION).hexdigest(),
    'scope':('Standalone authored asset and motor commands with independent continuous pure VBD. '
        if authored else 'Continuous pure VBD from the source initial state, with live native rim and mouth observations. '
        if a.observed_bag_controls else 'Continuous pure VBD from the identified source state; only starting state and subsequent motor commands read from source; no later parent poses. ')+
        'Immutable original frame-zero FK/material reference; no NN inference.'}
if a.observed_bag_controls:
    result.update(observed_bag_controls=True, source_initial_state=str(a.source),
                  track_bag_rim_during_grasp=True, track_bag_mouth_for_release=True)
result.pop('forbidden_solver_calls',None)
if source_diagnostics:result['source_model_diagnostics']=source_diagnostics
if a.case=='w1_dual':
    from wp_vbd.w1_dual_grasp_scene import assess_recording, scene_settings
    required=scene_settings(run['style'])['duration']
    result['full_authored_timeline_recorded']=a.start_frame==0 and result['physical_seconds']>=required-1e-9
    result['minimum_recorded_tet_ratio']=audit['minimum_volume_ratio']
    result['native_task_audit']=assess_recording(a.output,result,native_reference=True)
(a.output/'run.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(audit),flush=True)
if not audit['valid']:raise SystemExit(1)
