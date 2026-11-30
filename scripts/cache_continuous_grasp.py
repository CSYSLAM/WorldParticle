"""Frozen causal A1 prefixes from a continuous independent VBD teacher.

Explicit offline teacher forcing; never an autonomous inference path.
The native dynamics solvers are forbidden during feature extraction.
"""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'.local/p0/torchinductor'))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--case',choices=('franka','piper','cloth','twist','w1'),required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--window-fractions',type=float,nargs='+',help='Optional phase starts as fractions of reference duration')
p.add_argument('--queries-per-window',type=int,default=16)
p.add_argument('--cold-start-queries',type=int,default=0,help='Also label the initial intervals with their real partially empty causal history')
p.add_argument('--cold-start-only',action='store_true')
p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
p.add_argument('--allow-native-continuation',action='store_true',help='Explicitly admit a separately labeled offline native continuation with its original asset reference')
p.add_argument('--diagnostic-only',action='store_true',help='Mark the extracted shard unusable for optimization')
p.add_argument('--final-latent-cache',action='store_true',help='Store final frozen causal features once instead of copying full history at every query; post-encoding training only')
p.add_argument('--query-stride',type=int,default=1,help='Retain every Nth query while still observing every teacher interval; training defaults to the complete trajectory')
p.add_argument('--teacher-physical-history',action='store_true',
    help='Cloth only: after capturing current features, evaluate/commit physical contact history at the Native endpoint for the next query')
p.add_argument('--initial-own-prefixes',type=Path,
    help='Initialize a full Native recovery cache from its exact-source committed own history, rather than an empty memory')
p.add_argument('--probe-native-acceptance',action='store_true',
    help='Diagnostic only: substitute the Native pose after feature capture to verify the accepted-history fixed point')
a=p.parse_args()
if a.query_stride<1:p.error('Positive query stride required')
if a.teacher_physical_history and a.case!='cloth':p.error('Native accepted-history collection is currently verified only for cloth')
if a.probe_native_acceptance and (not a.diagnostic_only or a.case!='cloth' or a.teacher_physical_history):
    p.error('Oracle acceptance is an explicit cloth diagnostic, never training data or a model rollout')
if a.initial_own_prefixes and not (a.case=='cloth' and a.allow_native_continuation
        and a.teacher_physical_history and a.cold_start_only and a.final_latent_cache):
    p.error('Own-history initialization requires a cloth Native continuation, accepted-history policy, reference-start-only and final latent caching')
os.environ['WP_VBD_NEWTON_ROOT']=str(ROOT/'.local/newton_pinned_25298')
from wp_vbd.newton_source import activate_newton_source
activate_newton_source()
from wp_vbd.gpu_ownership import claim_cuda
owner=claim_cuda(a.device,ROOT)
import numpy as np
import torch
import warp as wp
import newton
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.surface_joint_scene import export_model
from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
from wp_vbd.cached_dynamics import cache_frame,cpu,pack_state
from wp_vbd.contact_correction_cache import snapshot
from wp_vbd.inference_policy import configure
from wp_vbd import contact_response_trust,math3d as so3
from wp_vbd.data import State
torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
run=json.loads((a.reference/'run.json').read_text());params=run['physical_parameters']
continuation=run['mode']=='continuous_pure_vbd_continuation'
if continuation and not a.allow_native_continuation:p.error('Native continuations require explicit --allow-native-continuation')
if continuation and not a.diagnostic_only:
    audit=a.reference/'continuation_audit.json'
    if not audit.exists() or json.loads(audit.read_text()).get('status')!='PASS':
        raise ValueError('Trainable native continuations require a separate passing continuation_audit.json')
if run['mode'] not in ('continuous_pure_vbd_teacher','continuous_pure_vbd_continuation') or run['status']!='COMPLETE' or not run['endpoint_audit']['valid']:
    raise ValueError('An audited continuous native reference is required')
with np.load(a.reference/'trajectory.npz') as tape:arrays={k:tape[k].copy() for k in tape.files}
if a.case!='twist':
    if run.get('authored_motor_schedule'):
        if continuation or run['source_start_frame']:
            raise ValueError('Standalone control plans must retain their original frame-zero reference')
        initial_q=np.asarray(run.get('reference_joint_coordinates',arrays['motor_target'][0]),dtype=np.float32)
    else:
        with np.load(Path(run['source_motor_schedule'])/'trajectory.npz') as tape:
            initial_q=tape['joint_position'][0].copy() if 'joint_position' in tape else tape['motor_target'][0].copy()
if a.case=='w1':
    from wp_vbd.w1_bag_scene import build
    e=build(wp,newton,asset=run['asset'],output=a.output.parent/'continuous_w1_asset',device=a.device,
        initialize_controls=False,substeps=3,friction=run['friction'],bag_profile=run['bag_profile'],bag_grip=run['bag_grip'])
    q=e.model.joint_q.numpy().copy();q[:e.robot_coordinates]=initial_q[:e.robot_coordinates];initial_q=q
    windows=[.0,.45,.7,1.0,1.8,2.65,3.1,3.65,4.2]
elif a.case=='piper':
    from wp_vbd.piper_soft_place_scene import build
    e=build(wp,newton,asset=run['asset'],output=a.output.parent/'continuous_piper_asset',device=a.device,initialize_controls=False,friction=params['friction'])
    windows=[1.25,1.55,1.9,2.35,3.7]
elif a.case=='twist':
    from wp_vbd.cloth_twist_scene import build
    e=build(wp,newton,device=a.device,**run['parameters'])
    windows=[0.,.6,1.6,2.8,4.5]
elif a.case=='cloth':
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options
    e=build(wp,newton,device=a.device,initialize_controls=False,substeps=3,**recorded_build_options(run))
    windows=[0.,.12,.24,.36,.48,.60,.72,.90,1.30,2.10,3.35]
else:
    from wp_vbd.franka_vbd_scene import build
    e=build(wp,newton,device=a.device,initialize_controls=False,substeps=3,material_mu=params['tet_material'][0],
        material_lambda=params['tet_material'][1],arm_drive_ke=params['arm_drive_ke'],grasp_x=params['grasp_x'],
        grasp_yaw=params['grasp_yaw'],grasp_height=params['grasp_height'],grip_open=params['grip_open'],grip_closed=params['grip_closed'])
    windows=[2.05,2.35,2.65,2.95,3.65]
if a.case!='twist':
    e.model.joint_q.assign(initial_q);ref=e.model.state();newton.eval_fk(e.model,e.model.joint_q,e.model.joint_qd,ref);wp.copy(e.model.body_q,ref.body_q)
    if run.get('authored_motor_schedule'):
        # CPU and CUDA FK can differ by one FP32 ulp. Validate the asset,
        # then retain the Native teacher's exact immutable reference bits.
        original_body=arrays['body_pose'][0]
        if not np.allclose(e.model.body_q.numpy(),original_body,atol=2e-6,rtol=0):
            raise ValueError('Standalone initial FK does not match its immutable reference')
        if hashlib.sha256(original_body.tobytes()).hexdigest()!=run['reference_body_pose_sha256']:
            raise ValueError('Standalone initial body pose is not the declared Native rest reference')
        e.model.body_q.assign(original_body)
if a.window_fractions is not None:
    if any(not 0<=f<1 for f in a.window_fractions):p.error('Window fractions must lie in [0,1)')
    windows=[f*float(arrays['physical_time'][-1]) for f in a.window_fractions]
if a.queries_per_window<1:p.error('Positive query count required')
if a.cold_start_queries<0 or a.cold_start_only and not a.cold_start_queries:p.error('Positive cold-start count required for cold-only extraction')
window_specs=[(t,16,a.queries_per_window) for t in windows]
if a.cold_start_queries:window_specs.insert(0,(0.,0,a.cold_start_queries))
if a.cold_start_only:window_specs=window_specs[:1]
e.control=e.model.control()
def forbid(*args,**kwargs):raise AssertionError('No native dynamics during offline prefix extraction')
for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
    cls.__init__=functools.wraps(cls.__init__)(forbid);cls.step=forbid
saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
initial_own_history=None;initial_history_report=dict(policy='reference_window_empty_history_v1')
if a.initial_own_prefixes:
    from native_continuation_history import load_initial_history
    initial_own_history,initial_history_report=load_initial_history(a.initial_own_prefixes,run,arrays,saved['model'])
config=configure({**saved['model_config'],'persistent_rigid_friction':True,'rigid_contact_increment_trust':True,
    'direct_learned_slip_correction':False,'direct_surface_learned_slip_correction':False,
    'direct_surface_normal_correction':False,'direct_grasp_mode_projection':False,'mimic_metric_tangent':True,
    'contact_aware_warm_start':a.case!='w1'},'assembly')
network=MixedSolver(config).to(a.device).eval();network.load_state_dict(saved['model'],strict=True)
response=network.direct_response;response.maximum_fraction=0.
native_target_projection_count=0;native_target_projection_maximum_m=0.
def assign(native,index):
    for name,key in [('particle_q','particle_position'),('particle_qd','particle_velocity'),('body_q','body_pose'),('body_qd','body_velocity')]:
        destination=getattr(native,name)
        if destination is not None:destination.assign(arrays[key][index])
        elif arrays[key][index].size:raise ValueError('Reference has bodies missing from the reconstructed asset')
    native.clear_forces()
def target(index,scene):
    global native_target_projection_count,native_target_projection_maximum_m
    n=e.model.particle_count;b=e.model.body_count
    x=scene.rest_x[None].clone();q=scene.rest_q[None].clone();v=torch.zeros_like(x);omega=torch.zeros_like(x)
    x[:,:n]=torch.as_tensor(arrays['particle_position'][index],device=x.device,dtype=x.dtype)
    v[:,:n]=torch.as_tensor(arrays['particle_velocity'][index],device=x.device,dtype=x.dtype)
    pose=torch.as_tensor(arrays['body_pose'][index],device=x.device,dtype=x.dtype)
    q[:,n:n+b]=so3.normalize(pose[None,:,3:]);x[:,n:n+b]=pose[None,:,:3]+so3.rotate(q[:,n:n+b],scene.body_com[n:n+b])
    velocity=torch.as_tensor(arrays['body_velocity'][index],device=x.device,dtype=x.dtype)
    v[:,n:n+b]=velocity[None,:,:3];omega[:,n:n+b]=velocity[None,:,3:]
    result=State(x,q,v,omega)
    if a.teacher_physical_history or a.probe_native_acceptance:
        # Apply the same bounded Float32 mimic observation used for Native
        # input reads. This changes only robot roundoff, never cloth states.
        from wp_vbd.native_mimic_roundoff import project
        result,detail=project(scene,result)
        if not torch.equal(result.x[:,:n],x[:,:n]):raise AssertionError('Native material labels changed')
        if detail is not None:
            native_target_projection_count+=1
            native_target_projection_maximum_m=max(native_target_projection_maximum_m,detail['maximum_position_correction'])
    return result
samples=[];pending=None;current_target=None;time=0.;current_index=0;physical_context=[]
after_feature_capture=False;teacher_history_rows=0;teacher_history_commits=0
def forbid_future_encoding(module,args):
    if after_feature_capture:raise AssertionError('No encoder call is allowed after exposing the Native endpoint')
encoding_guard=network.protected_response.hierarchy.register_forward_pre_hook(forbid_future_encoding)
oracle_acceptance_queries=0
if a.probe_native_acceptance:
    from wp_vbd import direct_acceptance
    from wp_vbd.data import State
    original_choose=direct_acceptance.choose
    def accept_reference(scene,state,start,update,**kwargs):
        global oracle_acceptance_queries
        if not after_feature_capture:raise AssertionError('Oracle endpoint cannot precede current encoding')
        oracle_acceptance_queries+=1
        return (State(current_target.x,current_target.q,state.v,state.omega,state.history),
            torch.ones(len(state.x),device=state.x.device,dtype=torch.bool),state.x.new_ones(len(state.x)))
    direct_acceptance.choose=accept_reference
original_response=response.forward
def capture(backbone,scene,state,start,dt,**kwargs):
    global pending,after_feature_capture
    pending=dict(frame=cache_frame(backbone,scene,state,start,dt,current_target,
        dict(case=a.case,time=time,time_start=time,time_end=time+dt,label_kind='PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT',
            native_refinement=run['reference_refinement'],reference=str(a.reference),native_index=current_index,
            native_continuation=continuation,source_time_start=time+run.get('source_start_time_s',0.)),kwargs,config),
        history=({k:cpu(v) for k,v in response.temporal_input.items() if k.endswith('valid')}
                 if a.final_latent_cache else cpu(response.temporal_input)),
        native_joint_target=cpu(wp.to_torch(e.control.joint_target_q)) if e.control.joint_target_q is not None else torch.empty(0),
        context_frames=[] if a.final_latent_cache else list(physical_context[-16:]))
    result=original_response(backbone,scene,state,start,dt,**kwargs)
    if a.final_latent_cache:
        if response.last_latent is None:raise ValueError('Missing final causal feature')
        pending['final_latent']=cpu(response.last_latent)
    after_feature_capture=True
    return result
response.forward=capture
original_encode=response.encode_features
def encode(backbone,scene,features):
    z=original_encode(backbone,scene,features)
    if not a.final_latent_cache:pending['spatial_latent']=cpu(z)
    return z
response.encode_features=encode
original_filter=contact_response_trust.filter_fields
def filter_fields(scene,state,start,fields,dt,contact,mass_inverse,**kwargs):
    pending['contact_packet']=snapshot(scene,contact,mass_inverse,kwargs['seed_velocity'])
    return original_filter(scene,state,start,fields,dt,contact,mass_inverse,**kwargs)
contact_response_trust.filter_fields=filter_fields
with torch.no_grad():
    for number,(first_time,warmup,query_count) in enumerate(window_specs):
        physical_context=[]
        first=round(first_time*180)
        assign(e.state_0,first)
        with_self=bool(run['solver_configuration'].get('particle_enable_self_contact'))
        if with_self:
            from wp_vbd.self_contact_scene import export_model as export_self
            from wp_vbd.self_contact_runtime import SelfContactExampleSolver
            scene=export_self(e.model,run['solver_configuration'],run['scene'],newton,1/180,a.device,
                motion_budget=.03 if a.case=='twist' else .012,broad_phase='kdtree',max_rows=200000,
                full_surface=a.case=='cloth',allow_mimic=a.case=='cloth')
        else:scene=export_model(e.model,run['solver_configuration'],run['scene'],newton,1/180,a.device)
        # Standalone cloth teachers do not necessarily record learned-runtime settings.
        # Match the deployment runner's default when extracting their A1 features.
        support_scale=params.get('soft_tangent_support_scale',64. if a.case=='cloth' else 8.)
        scene.metadata.update(detection_motion_budget=.03 if a.case=='twist' else .012,bounded_motion_forecast_target_only=True,
            joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',articulation_material_motion_modes=not with_self or a.case=='cloth',
            independent_object_motion_modes=not with_self or a.case=='cloth',soft_tangent_support_scale=support_scale,force_aware_material_anticipation=True,
            compact_numerical_diagnostics=True,repair_native_mimic_roundoff=True,surface_tangent_memory=True,
            surface_tangent_history_capacity=8192)
        if a.case=='w1':
            scene.metadata.update(joint_tree_extra_columns=8,separate_coarse_ray_step=True,
                soft_tangent_support_scale=run['soft_tangent_support_scale'],rigid_tangent_support_scale=64.,
                repair_metric_ray_roundoff=True,elastic_shape_response=run['elastic_shape_response'],
                contact_aware_warm_start=False)
            scene.periodic_bending=run['periodic_bending']
        runtime=(SelfContactExampleSolver if with_self else SurfaceJointExampleSolver)(network,scene,1/180,wp,newton,e.model,e.state_0)
        if initial_own_history is not None:
            if first or warmup or number:raise ValueError('Committed own history initializes only the reference-start window')
            from wp_vbd.cached_dynamics import device_values
            runtime.history=device_values(initial_own_history,a.device)
        if a.teacher_physical_history:
            from wp_vbd.data import State
            from wp_vbd import self_contact_system,surface_joint_system
            physics=self_contact_system if with_self else surface_joint_system
            original_rows=physics.rows;original_finish=physics.finish
            def native_rows(scene,state,start,context):
                global teacher_history_rows
                if after_feature_capture:
                    # Labels become accepted PAST only after this query's
                    # encoder has completed. Preserve the evaluator's velocity
                    # convention; only the endpoint pose owns this force update.
                    state=State(current_target.x,current_target.q,state.v,state.omega,state.history)
                    teacher_history_rows+=1
                return original_rows(scene,state,start,context)
            def native_finish(scene,start,output,context,accepted):
                global teacher_history_commits
                if not after_feature_capture:raise AssertionError('Teacher history cannot precede feature capture')
                teacher=State(current_target.x,current_target.q,output.v,output.omega,output.history)
                history=original_finish(scene,start,teacher,context,accepted).history
                teacher_history_commits+=1
                return State(output.x,output.q,output.v,output.omega,history)
            physics.rows=native_rows;physics.finish=native_finish
        for offset in range(warmup+query_count):
            index=first+offset;current_index=index;time=index/180
            if index+1>=len(arrays['physical_time']):raise ValueError('Context/query window exceeds reference duration')
            assign(e.state_0,index)
            if a.case=='twist':
                pins=torch.as_tensor(e.pins,device=a.device,dtype=torch.long)
                for state in (e.state_0,e.state_1):
                    wp.to_torch(state.particle_q).index_copy_(0,pins,torch.as_tensor(arrays['particle_position'][index+1,e.pins],device=a.device))
                    wp.to_torch(state.particle_qd).index_copy_(0,pins,torch.as_tensor(arrays['particle_velocity'][index+1,e.pins],device=a.device))
            else:e.control.joint_target_q.assign(arrays['motor_target'][index+1])
            current_target=target(index+1,scene)
            after_feature_capture=False
            rows_before=teacher_history_rows;commits_before=teacher_history_commits
            runtime.step(e.state_0,e.state_1,e.control,None,1/180)
            if a.teacher_physical_history and (teacher_history_rows!=rows_before+1 or teacher_history_commits!=commits_before+1):
                raise AssertionError('Exactly one post-encoding Native force update/commit is required')
            if offset>=warmup and (offset-warmup)%a.query_stride==0:samples.append(pending)
            if not a.final_latent_cache:physical_context.append(pending['frame'])
            if (offset+1)%60==0:print('Native teacher queries',offset+1,'/',warmup+query_count,flush=True)
        print('Cached native phase',number+1,'/',len(window_specs),'samples',len(samples),flush=True)
        if a.teacher_physical_history:physics.rows=original_rows;physics.finish=original_finish
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.checkpoint.open('rb') as stream:parent_sha=hashlib.file_digest(stream,'sha256').hexdigest()
data=dict(schema='own_input_native_endpoint_v43',case=a.case,parent_checkpoint=str(a.checkpoint),
    parent_checkpoint_sha256=parent_sha,samples=samples,query_count=len(samples),valid_for_training=not a.diagnostic_only,
    device=a.device,native_continuation=continuation,source_model_trajectory=run['source_motor_schedule'] if continuation else None,
    reference_pose_contract=run['reference_pose_contract'],native_steps=run['native_dynamics_calls'],
    reference=str(a.reference),native_calls_during_extraction=0,
    cold_start_queries=a.cold_start_queries,
    initial_history=initial_history_report,
    initial_temporal_history=({k:cpu(v) for k,v in initial_own_history.items() if k.startswith('_learned_time_')}
                              if initial_own_history is not None else None),
    query_stride=a.query_stride,
    physical_history_policy=('oracle_native_endpoint_diagnostic' if a.probe_native_acceptance else
        'native_endpoint_after_current_encoding_v2' if a.teacher_physical_history else 'zero_nn_endpoint_v1'),
    teacher_history_force_updates=teacher_history_rows,teacher_history_commits=teacher_history_commits,
    oracle_acceptance_queries=oracle_acceptance_queries,
    native_target_roundoff_projection_count=native_target_projection_count,
    native_target_maximum_position_projection_m=native_target_projection_maximum_m,
    native_body_observation=('same_bounded_roundoff_projection_as_input'
        if a.teacher_physical_history or a.probe_native_acceptance else 'normalized_raw_native'),
    future_native_pose_used_by_current_encoder=False,
    cache_mode='frozen_final_latent' if a.final_latent_cache else 'raw_causal_prefix',
    current_encoding_allowed=not a.final_latent_cache,clock_contract='authored_fixed_h_teacher_forcing',
    scope='Continuous native endpoints; causal past only. Reference-start queries use empty memory or the declared exact-source own history. NN correction disabled; frozen encoder used only for latent/history. Labels never restart native dynamics per sample.')
torch.save(data,a.output)
summary={k:v for k,v in data.items() if k not in ('samples','initial_temporal_history')}
if data.get('initial_temporal_history') is not None:
    summary['initial_temporal_history_shapes']={k:list(v.shape) for k,v in data['initial_temporal_history'].items()}
a.output.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Saved',len(samples),'continuous native prefixes',flush=True)
