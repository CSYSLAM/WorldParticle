"""Record independent shared-model cloth_twist states without rendering each substep."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'model_releases/shared_vbd_v56_panel_flow/model.pt')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--frames',type=int,default=660)
    parser.add_argument('--window',action='store_true',help='Display accepted model states in a Newton window while recording')
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--gpu-memory-gib',type=float,default=12.)
    parser.add_argument('--physics-device',choices=('cpu',),help='Optional CPU physical operators with CUDA neural blocks')
    parser.add_argument('--resolution',type=int,help='Explicit lower resolution cloth grid preview')
    parser.add_argument('--state-interval',type=int,default=0,help='Save exact native/accepted-history states every N video frames')
    parser.add_argument('--path-subdivision-depth',type=int,default=0)
    parser.add_argument('--resume-state',type=Path);parser.add_argument('--resume-recording',type=Path)
    parser.add_argument('--resume-smaller-timestep',action='store_true',help='Explicit own-state continuation with smaller physical steps')
    parser.add_argument('--resume-exact-search',action='store_true',
                        help='Verify bitwise equivalence on the saved state before resuming with the shorter search')
    parser.add_argument('--neural-graphs',action='store_true');parser.add_argument('--profile',action='store_true')
    parser.add_argument('--exhaustive-line-search',action=argparse.BooleanOptionalAction,default=None,
                        help='Measure the old all-ray schedule after a proposal has been accepted')
    parser.add_argument('--neural-precision',choices=('fp32','bf16'),default='fp32')
    parser.add_argument('--simulation-substeps',type=int,help='Explicit numerical preview; changes h while retaining original60Hz controls')
    parser.add_argument('--adaptive-substeps',action='store_true',
                        help='Try two certified steps per frame and use three when motion or acceptance requires it')
    parser.add_argument('--self-motion-budget',type=float,default=.005)
    parser.add_argument('--self-contact-broad-phase',choices=('kdtree','gpu_bvh'),
                        help='Defaults to CUDA BVH on GPU and kdtree on CPU. Resumes retain their recorded backend.')
    parser.add_argument('--maximum-self-contact-rows',type=int,default=2000000,help='Complete candidate capacity; does not truncate or change detection geometry')
    parser.add_argument('--persistent-self-sides',action=argparse.BooleanOptionalAction,default=None,
        help='Remember accepted interior contact directions; defaults on for finite-overlap frozen-witness models')
    parser.add_argument('--compact-self-contact-history',action=argparse.BooleanOptionalAction,default=None,
                        help='Store only accepted interior side history; defaults on for new recordings')
    parser.add_argument('--execution-policy',choices=('reference','assembly'),default='assembly')
    parser.add_argument('--test-final',action='store_true',help='Run the original official terminal assertions after the requested timeline')
    parser.add_argument('--duty-cycle',type=float,default=.25);args=parser.parse_args()
    if args.frames<1 or not 0<args.duty_cycle<=1:parser.error('Positive frames and duty in(0,1] required')
    if args.simulation_substeps is not None and args.simulation_substeps<1:parser.error('Positive simulation substeps required')
    if args.state_interval<0:parser.error('Nonnegative saved-state interval required')
    if not 0<=args.path_subdivision_depth<=8:parser.error('Path subdivision depth in [0,8] required')
    if bool(args.resume_state)!=bool(args.resume_recording):parser.error('Both own-state resume arguments required')
    if args.adaptive_substeps and (args.simulation_substeps is not None or args.resume_state):
        parser.error('Adaptive frames start a fresh recording without a fixed substep override')
    if args.resume_exact_search and (not args.resume_state or args.exhaustive_line_search or args.resume_smaller_timestep):
        parser.error('Exact-search continuation uses the same timestep and the shorter search')
    parent_raw=(args.resume_recording/'recording.json').read_bytes() if args.resume_recording else None
    parent=json.loads(parent_raw) if parent_raw is not None else None
    if args.compact_self_contact_history is None:
        args.compact_self_contact_history=parent.get('compact_self_contact_history',False) if parent else True
    if args.exhaustive_line_search is None:
        args.exhaustive_line_search=parent.get('self_contact_exhaustive_search',True) if parent and not args.resume_exact_search else False
    recorded_backend=parent.get('self_contact_broad_phase','kdtree') if parent is not None else None
    owns_cuda_physics=args.device.startswith('cuda') and args.physics_device is None
    if args.self_contact_broad_phase is None:
        args.self_contact_broad_phase=recorded_backend or ('gpu_bvh' if owns_cuda_physics else 'kdtree')
    if args.self_contact_broad_phase=='gpu_bvh' and not owns_cuda_physics:
        parser.error('CUDA BVH requires CUDA physical operators')
    if recorded_backend is not None and args.self_contact_broad_phase!=recorded_backend:
        parser.error('Own-state continuation must retain the recorded self-contact broad phase')
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    from wp_vbd.newton_source import activate_newton_source,source_record
    activate_newton_source()
    if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(args.device,ROOT)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_scene import export_model,authored_full_surface
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.neural_cuda_graph import enable_attention_replay,attention_replay_report
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device,args.gpu_memory_gib)
    physical_device=args.physics_device or args.device
    if args.physics_device and not args.device.startswith('cuda'):parser.error('CPU physics routing requires a CUDA neural device')
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(physical_device)
    if physical_device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    from wp_vbd.inference_policy import configure
    model_config=stored['model_config'] if 'model_config' in stored else stored['config']['model']
    config=configure({**model_config,'particle_self_contact_v58':True},args.execution_policy)
    if args.persistent_self_sides is None:
        args.persistent_self_sides=bool(config.get('learned_contact_repair',False) and not config.get('self_contact_refresh_geometry',False))
    network=MixedSolver(config).to(physical_device).eval();network.load_state_dict(stored['model'])
    if args.neural_graphs:enable_attention_replay(network)
    from wp_vbd.neural_precision import NeuralPrecision
    precision=NeuralPrecision(network.protected_response,args.neural_precision,args.device)
    bridge=None
    if args.physics_device:
        from wp_vbd.neural_device_bridge import NeuralDeviceBridge
        bridge=NeuralDeviceBridge(network.protected_response,args.device)
    viewer=newton.viewer.ViewerNull(num_frames=args.frames)
    example,configurations,_=make_example('cloth.example_cloth_twist',reference=False,viewer=viewer,preserve_defaults=True)
    assert len(configurations)==1
    preview_asset=None
    if args.resolution is not None:
        from wp_vbd.cloth_twist_preview import resize_example
        preview_asset=resize_example(example,args.resolution,wp,newton)
    from wp_vbd.live_view import LiveView
    live=LiveView(example.model,enabled=args.window,position=(2.25,0.,0.),target=(0.,0.,0.))
    original_dt=example.sim_dt
    if args.adaptive_substeps:
        example.sim_substeps=3
        example.sim_dt=example.frame_dt/3
    elif args.simulation_substeps is not None:
        example.sim_substeps=args.simulation_substeps;example.sim_dt=example.frame_dt/example.sim_substeps
    controller_clock={'kind':'native_source_gpu_clock'}
    if physical_device=='cpu':
        from wp_vbd.cloth_twist_cpu_clock import install
        controller_clock=install(example)
    calls={'construct':0,'step':0};constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No full VBD during model recording')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No full VBD step during recording')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    scene=export_model(example.model,configurations[0][1],'cloth.example_cloth_twist',newton,example.sim_dt,physical_device,
        motion_budget=args.self_motion_budget,full_surface=authored_full_surface(example),broad_phase=args.self_contact_broad_phase,max_rows=args.maximum_self_contact_rows,
        path_subdivision_depth=args.path_subdivision_depth)
    scene.metadata.update(detection_motion_budget=args.self_motion_budget,bounded_motion_forecast_target_only=True,
        force_aware_material_anticipation=True,compact_numerical_diagnostics=True,
        skip_consumed_self_contact_rays=not args.exhaustive_line_search)
    if args.persistent_self_sides:
        if not config.get('learned_contact_repair',False):raise ValueError('Persistent sides require the finite-overlap contact policy')
        scene.metadata.update(persistent_self_contact_sides=True,self_side_history_capacity=args.maximum_self_contact_rows,
                              compact_self_contact_history=args.compact_self_contact_history)
    solver=SelfContactExampleSolver(network,scene,example.sim_dt,wp,newton,example.model,example.state_0,learned=True)
    original_step=solver.step
    work={'analytic_predictor_rounds':0,'local_contact_repair_calls':0,'attempted_substeps':0}
    @functools.wraps(original_step)
    def physical_step(*a,**kw):
        precision.verify_physical_boundary()
        previous=solver.last_diagnostic
        work['attempted_substeps']+=1
        try:
            value=original_step(*a,**kw)
            precision.verify_physical_boundary()
        finally:
            info=solver.last_diagnostic
            if info is not None and info is not previous:
                work['analytic_predictor_rounds']+=info.get('analytic_predictor_rounds_executed',0)
                work['local_contact_repair_calls']+=info.get('contact_repair_calls',0)
        return value
    solver.step=physical_step
    example.solver=solver;neural={'calls':0,'seconds':0.};query={'calls':0,'seconds':0.};neural_begin=[]
    frame_stepper=None
    if args.adaptive_substeps:
        if not args.persistent_self_sides:
            raise ValueError('Adaptive frames require accepted self-contact side memory')
        from wp_vbd.cloth_twist_frame_steps import ClothTwistFrameSteps
        frame_stepper=ClothTwistFrameSteps(example,solver,wp)
    def sync():
        if args.device.startswith('cuda'):torch.cuda.synchronize()
    def before(*unused):
        if args.profile:sync();neural_begin.append(time.perf_counter())
    def after(*unused):
        neural['calls']+=1
        if args.profile:sync();neural['seconds']+=time.perf_counter()-neural_begin.pop()
    neural_module=network.protected_response.hierarchy if config.get('direct_state_response',False) else network.protected_response
    neural_module.register_forward_pre_hook(before);neural_module.register_forward_hook(after)
    original_query=solver.oracle.query
    def measured_query(*a,**kw):
        began_query=time.perf_counter();result=original_query(*a,**kw);query['calls']+=1
        if args.profile:sync()
        query['seconds']+=time.perf_counter()-began_query;return result
    solver.oracle.query=measured_query
    positions=np.lib.format.open_memmap(args.output/'particle_position.npy',mode='w+',dtype=np.float32,
        shape=(args.frames+1,example.model.particle_count,3))
    positions[0]=example.state_0.particle_q.numpy();positions.flush()
    np.savez_compressed(args.output/'static.npz',rest=example.model.particle_q.numpy(),faces=example.faces,
        pinned=scene.fixed_particle_ids.cpu().numpy())
    began=time.perf_counter();frames=0;failure=None;timings=[];prefix_neural_calls=0
    result={'status':'RECORDING_INDEPENDENT_MODEL_STATES','demo':'cloth.example_cloth_twist','requested_frames':args.frames,
        'newton_source':source_record(),'execution_policy':args.execution_policy,'particle_count':example.model.particle_count,
        'maximum_self_contact_rows':args.maximum_self_contact_rows,
        'persistent_self_contact_sides':args.persistent_self_sides,
        'compact_self_contact_history':args.persistent_self_sides and args.compact_self_contact_history,
        'neural_counter_scope':'protected_response.hierarchy' if config.get('direct_state_response',False) else 'protected_response',
        'frames':0,'physical_seconds':0.,'physical_dt':None if frame_stepper else example.sim_dt,
        'physical_substeps_per_frame':None if frame_stepper else example.sim_substeps,
        'frame_dt':example.frame_dt,'source_fps':example.fps,'device':args.device,'physical_device':physical_device,'checkpoint_step':stored['step'],
        'original_physical_dt':original_dt,'explicit_numerical_preview':original_dt!=example.sim_dt,
        'preview_asset':preview_asset,'explicit_geometry_preview':preview_asset is not None,
        'rotation_angular_velocity_rad_s':example.rot_angular_velocity,'rotation_end_seconds':example.rot_end_time,
        'controller_clock':controller_clock,
        'self_motion_budget_m':args.self_motion_budget,
        'self_contact_broad_phase':args.self_contact_broad_phase,
        'self_contact_exhaustive_search':args.exhaustive_line_search,
        'self_path_subdivision_depth':args.path_subdivision_depth,
        'time_step_schedule':[] if frame_stepper else [
            {'first_frame':0,'physical_dt':example.sim_dt,'substeps_per_frame':example.sim_substeps}],
        'checkpoint_sha256':digest(args.checkpoint),'effective_model_configuration':config,'failure':None,
        'teacher_trajectory_reads':0,'new_optimizer_updates':0,'duty_cycle':args.duty_cycle,
        'source_git_commit':__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'script_sha256':digest(Path(__file__)),'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual independent shared-model dynamics with original official asset/controller unless an explicit geometry preview is requested. Model numerical step count is recorded separately. No rendering during simulation, teacher input or default-asset quality certificate.'}
    if args.resume_state:
        saved=torch.load(args.resume_state,weights_only=True,map_location='cpu')
        if saved['checkpoint_sha256']!=result['checkpoint_sha256'] or saved['effective_model_configuration']!=config:
            raise ValueError('Own-state continuation must retain the exact checkpoint/configuration')
        if saved.get('persistent_self_contact_sides',False)!=args.persistent_self_sides:
            raise ValueError('Own-state continuation must retain its accepted contact-side policy')
        if saved.get('adaptive_substeps',False):
            raise ValueError('An adaptive source frame requires the original schedule and policy')
        if saved.get('compact_self_contact_history',False)!=result['compact_self_contact_history']:
            raise ValueError('Own-state continuation must retain its side-history layout')
        if any(saved[key]!=expected for key,expected in [('frame_dt',example.frame_dt),
            ('preview_asset',preview_asset),('self_motion_budget_m',args.self_motion_budget)]):
            raise ValueError('Own-state continuation must retain asset, timing and detection coverage')
        changed_dt=saved['physical_dt']!=example.sim_dt
        if changed_dt and (not args.resume_smaller_timestep or example.sim_dt>=saved['physical_dt']):
            raise ValueError('Explicitly declare a smaller continuation timestep')
        if not parent.get('all_model_tensor_values_unchanged') or parent['teacher_trajectory_reads'] or parent['full_vbd_prediction_calls']!={'construct':0,'step':0}:
            raise ValueError('Only an actual unchanged-weight independent model recording may resume')
        if parent['checkpoint_sha256']!=saved['checkpoint_sha256'] or parent['module_sha256']!=saved['module_sha256']:
            raise ValueError('Saved own state must bind its source recording')
        if digest(args.resume_recording/'static.npz')!=saved['static_sha256']:raise ValueError('Saved source static archive changed')
        with np.load(args.resume_recording/'static.npz') as previous,np.load(args.output/'static.npz') as current:
            if any(not np.array_equal(previous[k],current[k]) for k in previous.files):raise ValueError('Native preview asset changed')
        implementation_changes={k for k in result['module_sha256'] if result['module_sha256'][k]!=saved['module_sha256'].get(k)}
        allowed={'self_contact_geometry.py','self_contact_query.py','self_contact_runtime.py','self_contact_step.py','self_contact_scene.py'}
        if args.resume_exact_search:
            allowed={'rigid_contact_solver.py','direct_acceptance.py','self_contact_system.py'}
        if set(result['module_sha256'])!=set(saved['module_sha256']) or not implementation_changes<=allowed:
            raise ValueError('Continuation has unexpected implementation changes')
        if not args.resume_exact_search and implementation_changes and not args.path_subdivision_depth:
            raise ValueError('Declare the measured path refinement')
        previous_exhaustive=parent.get('self_contact_exhaustive_search',True)
        if args.exhaustive_line_search!=previous_exhaustive and not args.resume_exact_search:
            raise ValueError('Changing the search on continuation requires an exact-search comparison')
        if args.resume_exact_search and (changed_dt or not previous_exhaustive):
            raise ValueError('Exact-search continuation requires an exhaustive source at the same timestep')
        frames=saved['frames']
        schedule=saved.get('time_step_schedule',[{'first_frame':0,'physical_dt':saved['physical_dt'],
            'substeps_per_frame':round(saved['frame_dt']/saved['physical_dt'])}])
        expected_steps=sum((min(frames,schedule[i+1]['first_frame'] if i+1<len(schedule) else frames)-row['first_frame'])*row['substeps_per_frame']
            for i,row in enumerate(schedule) if row['first_frame']<frames)
        if not 0<frames<args.frames or frames>parent['frames'] or saved['physical_substeps']!=expected_steps:
            raise ValueError('A complete accepted source-frame boundary is required')
        prefix_neural_calls=saved.get('full_timeline_neural_calls')
        if prefix_neural_calls is None:
            parent_calls=parent.get('full_timeline_neural_calls',parent.get('neural_response',{}).get('calls'))
            if parent_calls==parent['physical_substeps']:
                prefix_neural_calls=saved['physical_substeps']
        previous=np.load(args.resume_recording/'particle_position.npy',mmap_mode='r')
        if not np.array_equal(previous[frames],saved['native']['0_particle_q'].numpy()):raise ValueError('Saved native pose differs from the source frame')
        positions[:frames+1]=previous[:frames+1];positions.flush()
        native_buffers=(example.state_0,example.state_1)
        def restore_saved_frame():
            example.state_0,example.state_1=native_buffers
            for index,native in enumerate(native_buffers):
                for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
                    if f'{index}_{name}' in saved['native']:
                        wp.to_torch(getattr(native,name)).copy_(saved['native'][f'{index}_{name}'])
            solver.history={k:v.to(physical_device).clone() for k,v in saved['history'].items()}
            solver.steps=saved['physical_substeps'];solver.physical_time=saved['sim_time']
            solver.previous_dt=saved['physical_dt']
            solver.last_diagnostic=None;solver.invalidate_resident_state()
            example.sim_time=saved['sim_time'];wp.to_torch(example.t).copy_(saved['controller_time'])
        restore_saved_frame()
        if args.resume_exact_search:
            def projected_frame(exhaustive):
                scene.metadata['skip_consumed_self_contact_rays']=not exhaustive
                restore_saved_frame()
                example.step();sync()
                values={name:wp.to_torch(getattr(example.state_0,name)).clone()
                        for name in ('particle_q','particle_qd')}
                return {**values,**{k:v.clone() for k,v in solver.history.items()},
                        'controller_time':wp.to_torch(example.t).clone()}
            reference=projected_frame(True)
            optimized=projected_frame(False)
            if reference.keys()!=optimized.keys() or any(not torch.equal(value,optimized[k])
                                                         for k,value in reference.items()):
                raise ValueError('Shorter search changed accepted pose, velocity, history or controller state')
            result['resume_search_equivalence']={'physical_substeps_per_trial':example.sim_substeps,
                                                  'positions_velocities_history_and_clock_bitwise_equal':True}
            restore_saved_frame()
            neural.update(calls=0,seconds=0.);query.update(calls=0,seconds=0.)
            work.update(analytic_predictor_rounds=0,local_contact_repair_calls=0,attempted_substeps=0)
            solver.oracle.queries=0
            if hasattr(solver.oracle.self_query,'side_orientation_holds'):
                solver.oracle.self_query.side_orientation_holds.zero_()
            began=time.perf_counter()
        if changed_dt:
            # Preserve the last accepted command phase and its angular rate:
            # next target = previous target + new h, rather than retaining a
            # large old-h target jump in a smaller physical interval.
            wp.to_torch(example.t).add_(example.sim_dt-saved['physical_dt'])
            schedule=[*schedule,{'first_frame':frames,'physical_dt':example.sim_dt,'substeps_per_frame':example.sim_substeps}]
        result['time_step_schedule']=schedule
        result['explicit_numerical_preview']=any(row['physical_dt']!=original_dt for row in schedule)
        result['resume']={'own_state':str(args.resume_state.resolve()),'own_state_sha256':digest(args.resume_state),
            'source_recording':str(args.resume_recording.resolve()),'source_recording_sha256':hashlib.sha256(parent_raw).hexdigest(),
            'starting_frame':frames,'starting_physical_seconds':frames*example.frame_dt,
            'source_module_changes':{k:{'before':saved['module_sha256'][k],'after':result['module_sha256'][k]} for k in sorted(implementation_changes)},
            'weights_asset_history_and_native_buffers_preserved':True,'physical_dt_preserved':not changed_dt,
            'controller_phase_adjustment_seconds':example.sim_dt-saved['physical_dt'] if changed_dt else 0.,'teacher_state_reads':0}
    session_start_frame=frames
    def persist():
        result.update(frames=frames,physical_substeps=solver.steps,physical_seconds=frames*example.frame_dt,
            accepted_physical_seconds=solver.physical_time,
            session_start_frame=session_start_frame,
            wall_seconds=time.perf_counter()-began,neural_response=neural,geometry_query=query,
            collision_queries=solver.oracle.queries,full_vbd_prediction_calls=calls,
            gpu_resource_budget=budget.report(),neural_graph_replay=attention_replay_report(network),neural_precision=precision.report())
        result['session_physical_work']=work
        if frame_stepper is not None:
            result['adaptive_substeps']={'frames_by_substeps':frame_stepper.frames_by_substeps,
                                         'two_step_retries':frame_stepper.retries}
        result['full_timeline_neural_calls']=None if prefix_neural_calls is None else prefix_neural_calls+neural['calls']
        broad_phase=solver.oracle.self_query.gpu_broad_phase
        if broad_phase is not None:result['self_contact_gpu_bvh_fallbacks']=broad_phase.fallbacks
        if bridge is not None:result['neural_device_bridge']=bridge.report()
        temporary=args.output/'recording.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(args.output/'recording.json')
    def save_state():
        source={}
        for index,native in enumerate((example.state_0,example.state_1)):
            for name in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f'):
                value=getattr(native,name,None)
                if value is not None:source[f'{index}_{name}']=wp.to_torch(value).detach().cpu().clone()
        saved={'frames':frames,'physical_substeps':solver.steps,'frame_dt':example.frame_dt,'physical_dt':example.sim_dt,
            'sim_time':example.sim_time,'controller_time':wp.to_torch(example.t).detach().cpu().clone(),'native':source,
            'history':{k:v.detach().cpu().clone() for k,v in solver.history.items()},
            'checkpoint_sha256':result['checkpoint_sha256'],'script_sha256':result['script_sha256'],
            'module_sha256':result['module_sha256'],'effective_model_configuration':config,'preview_asset':preview_asset,
            'self_motion_budget_m':args.self_motion_budget,'static_sha256':digest(args.output/'static.npz'),
            'persistent_self_contact_sides':args.persistent_self_sides,
            'compact_self_contact_history':result['compact_self_contact_history'],
            'adaptive_substeps':frame_stepper is not None,
            'time_step_schedule':result['time_step_schedule'],
            'full_timeline_neural_calls':result['full_timeline_neural_calls'],
            'scope':'Own independent model accepted state at a complete video-frame boundary, including both native buffers and causal history. No teacher state or model weights included.'}
        target=args.output/f'state_frame_{frames:06d}.pt';temporary=target.with_suffix('.tmp')
        torch.save(saved,temporary);temporary.replace(target)
    persist()
    try:
        while frames<args.frames and not (args.output/'STOP').exists():
            start=time.perf_counter()
            if frame_stepper is None:
                example.step()
            else:
                count=frame_stepper.advance()
                schedule=result['time_step_schedule']
                if not schedule or schedule[-1]['substeps_per_frame']!=count:
                    schedule.append({'first_frame':frames,'physical_dt':example.sim_dt,'substeps_per_frame':count})
            sync();timings.append(time.perf_counter()-start)
            frames+=1;positions[frames]=example.state_0.particle_q.numpy();positions.flush();budget.observe()
            persist();print(json.dumps({'frames':frames,'physical_seconds':result['physical_seconds'],'frame_compute_seconds':timings[-1],'wall_seconds':result['wall_seconds']}),flush=True)
            if not live.present(example.state_0,example.sim_time):
                if frames<args.frames:failure='Viewer closed before the requested timeline completed'
                break
            if args.state_interval and frames%args.state_interval==0:save_state()
            if args.device.startswith('cuda'):
                remaining=(time.perf_counter()-start)*(1/args.duty_cycle-1)
                while remaining>0:delay=min(.25,remaining);time.sleep(delay);remaining-=delay
        if args.test_final and frames==args.frames:
            result['authored_final_check']='RUNNING'
            example.test_final();result['authored_final_check']='PASS'
    except KeyboardInterrupt:failure='Interrupted owned recording; saved prefix is not a complete-task qualification'
    except (RuntimeError,ValueError,AssertionError) as error:failure=repr(error)
    finally:
        live.close();viewer.close();precision.close()
        if bridge is not None:bridge.close()
    unchanged=all(torch.equal(v,network.state_dict()[k].detach().cpu()) for k,v in stored['model'].items())
    assert unchanged and calls=={'construct':0,'step':0}
    np.save(args.output/'final_particle_velocity.npy',example.state_0.particle_qd.numpy())
    result['final_controller_time']=float(example.t.numpy()[0])
    result['side_orientation_holds']=int(solver.oracle.self_query.side_orientation_holds) if hasattr(solver.oracle.self_query,'side_orientation_holds') else 0
    result.update(status='MODEL_RECORDING_COMPLETE' if frames==args.frames and failure is None else 'MODEL_RECORDING_INCOMPLETE',
        failure=failure,all_model_tensor_values_unchanged=unchanged,frame_compute_seconds=timings,
        static_sha256=digest(args.output/'static.npz'))
    if failure and solver.last_diagnostic is not None:
        def serial(value):
            if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
            if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
            if isinstance(value,(tuple,list)):return [serial(v) for v in value]
            return value
        diagnostic_path=args.output/'terminal_solver_diagnostic.json'
        diagnostic_path.write_text(json.dumps(serial(solver.last_diagnostic),indent=2)+'\n')
        result['terminal_solver_diagnostic']=str(diagnostic_path)
    persist();print(json.dumps({k:result[k] for k in ['status','frames','physical_seconds','failure','wall_seconds']},indent=2),flush=True)
    if failure or frames!=args.frames:raise SystemExit(1)


if __name__=='__main__':main()
