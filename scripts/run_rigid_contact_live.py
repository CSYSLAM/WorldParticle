"""Research rigid-contact native viewer; geometry queries, no full VBD inference."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

STATELESS_CALLER_DEMOS=(
    'basic.example_basic_shapes','vbd.example_vbd_rigid_rigid_contact',
    'contacts.example_balance_bird','contacts.example_domino_spiral')


def start_step_profile(model, device, output):
    from wp_vbd import direct_response, geometric_response, rigid_contact_solver, rigid_static_support
    from wp_vbd import rigid_support_readout, temporal_dynamics
    from wp_vbd.execution_profile import ExecutionProfile
    from wp_vbd.rigid_contact_runtime import CollisionOracle, ContactExampleSolver
    from wp_vbd.rigid_contact_scene import RigidContactScene

    output.parent.mkdir(parents=True, exist_ok=True)
    profile = ExecutionProfile(model.protected_response, device, output, python_calls=False)
    profile.start()
    for owner, method, label in (
        (ContactExampleSolver, 'step', 'wp.rigid_substep'),
        (ContactExampleSolver, 'read', 'wp.rigid_state_read'),
        (CollisionOracle, 'query', 'wp.rigid_collision_query'),
        (type(model), 'forward', 'wp.rigid_model_including_physics'),
        (rigid_contact_solver, 'begin', 'wp.rigid_contact_initialization'),
        (rigid_contact_solver, 'rows', 'wp.rigid_contact_force_rows'),
        (RigidContactScene, 'update_graph', 'wp.rigid_graph'),
        (direct_response, 'inputs', 'wp.direct_feature_assembly'),
        (temporal_dynamics.TemporalDynamics, 'forward', 'wp.temporal_readout'),
        (geometric_response, 'split_response', 'wp.geometric_readout'),
        (rigid_static_support, 'stabilize', 'wp.rigid_static_support'),
        (rigid_support_readout, 'apply', 'wp.rigid_static_support'),
    ):
        profile.wrap(owner, method, label)
    return profile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',default='vbd.example_vbd_rigid_rigid_contact')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_hierarchy_v20/shared_strict.pt')
    from wp_vbd.inference_policy import POLICIES
    parser.add_argument('--execution-policy',choices=POLICIES,
                        help='Override the checkpoint inference plan while retaining its numerical model')
    parser.add_argument('--analytic-fallback-checkpoint',type=Path,help='Use this analytic-seed model only when a direct proposal is rejected')
    parser.add_argument('--plane-readout-checkpoint',type=Path,help='Use a trained normal readout on isolated symmetric plane contacts')
    parser.add_argument('--repair-rigid-overlap',action='store_true',
                        help='Repair excess normal overlap locally before rejecting a coupled inertial proposal')
    parser.add_argument('--causal-history',action='store_true',
                        help='Feed the neural temporal readout its previous accepted tokens')
    parser.add_argument('--closed-form-tangent-support',action='store_true',
                        help='Use the two-dimensional tangent spectrum instead of a 3x3 eigensolve')
    parser.add_argument('--packed-rigid-graph',action='store_true',
                        help='Batch rigid relation and component indexing during graph rebuilds')
    parser.add_argument('--packed-rigid-geometric-readout',action=argparse.BooleanOptionalAction,default=True,
                        help='Batch independent rigid bodies in the geometric response readout')
    parser.add_argument('--cache-rigid-kinematics',action=argparse.BooleanOptionalAction,default=None,
                        help='Reuse matching pose geometry within the same rigid substep')
    parser.add_argument('--compact-rigid-direct-rows',action=argparse.BooleanOptionalAction,default=True,
                        help='Reuse direct rigid contact geometry and assemble only consumed terminal row outputs')
    parser.add_argument('--rigid-force-graphs',action='store_true',
                        help='Replay rigid contact force and row validation kernels on CUDA')
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument('--neural-graphs',action='store_true',
                        help='Replay pure shared attention blocks on CUDA')
    replay.add_argument('--backbone-graphs',action='store_true',
                        help='Replay the shared neural backbone with padded rigid contact inputs')
    parser.add_argument('--temporal-graphs', action='store_true',
                        help='Replay the temporal readout with the current accepted history')
    parser.add_argument('--neural-precision', choices=('fp32', 'bf16'), default='fp32',
                        help='Optional BF16 arithmetic inside the shared rigid backbone')
    parser.add_argument('--collision-graph', action='store_true',
                        help='Replay an eligible fixed-buffer rigid collision query on CUDA')
    parser.add_argument('--packed-rigid-step-checks',action=argparse.BooleanOptionalAction,default=True,
                        help='Read the rigid acceptance and substep diagnostics together from the GPU')
    parser.add_argument('--stabilize-static-support',action='store_true',
                        help='Apply a bounded tangential impulse on established broad static support patches')
    parser.add_argument('--packed-static-support',action=argparse.BooleanOptionalAction,default=None,
                        help='Batch reductions for the bounded static support impulse')
    parser.add_argument('--support-readout-checkpoint',type=Path,
                        help='Predict the residual static support impulse magnitude from native supervision')
    parser.add_argument('--rigid-tangent-readout-checkpoint',type=Path,
                        help='Approximate the rigid tangential contact mobility with a bounded learned readout')
    parser.add_argument('--frames',type=int,default=300)
    parser.add_argument('--simulation-substeps',type=int,
                        help='Override rigid physical intervals per authored display frame')
    parser.add_argument('--settling-substeps',type=int,
                        help='Use fewer Domino substeps after every block tips and candidate travel is bounded')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--skip-caller-collision',action='store_true',
                        help='Omit duplicate rigid queries. Live Domino computes contacts only for the visible overlay')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--neural-device', choices=('cuda:0',),
                        help='Run the shared backbone on CUDA with rigid physics on CPU')
    parser.add_argument('--disable-learning',action='store_true')
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--profile',type=Path,
                        help='Save inclusive rigid substep timing ranges from an instrumented run')
    parser.add_argument('--test-final',action='store_true')
    parser.add_argument('--contact-stiffness',type=float,help='Override all shape contact ke before constructing the research scene')
    parser.add_argument('--contact-damping',type=float,help='Override all shape contact kd')
    parser.add_argument('--residual-rigid-contact-phase-damping', action=argparse.BooleanOptionalAction, default=None,
                        help='Apply the authored damping only to motion inside a rigid contact layer')
    parser.add_argument('--residual-rigid-overlap-onset-m', type=float,
                        help='Add a normal penalty above this measured rigid overlap')
    parser.add_argument('--friction',type=float,help='Override all shape mu; pair coefficients use the original geometric mean')
    parser.add_argument('--screenshot',type=Path)
    args=parser.parse_args()
    inference_device = args.neural_device or args.device
    if args.neural_device and (args.device != 'cpu' or args.disable_learning or args.analytic_fallback_checkpoint):
        parser.error('Split-device inference requires CPU physics and a single enabled shared model')
    if ((args.neural_graphs or args.temporal_graphs) and not args.device.startswith('cuda')
            or args.backbone_graphs and not inference_device.startswith('cuda')):
        parser.error('Neural graph replay requires CUDA')
    if args.collision_graph and not args.device.startswith('cuda'):
        parser.error('Collision graph replay requires CUDA')
    if args.rigid_force_graphs and (not args.compact_rigid_direct_rows or not args.device.startswith('cuda')):
        parser.error('Rigid force graph replay requires CUDA and compact rigid direct rows')
    if args.rigid_tangent_readout_checkpoint is not None and args.closed_form_tangent_support:
        parser.error('Select one tangent support operator')
    if args.profile is not None and args.profile.resolve() in (args.report.resolve(),args.report.with_suffix('.npz').resolve()):
        parser.error('Profiling, report and trajectory output paths must be distinct')
    if args.packed_static_support is None:
        args.packed_static_support=args.stabilize_static_support
    if args.skip_caller_collision and not args.headless and args.demo != 'contacts.example_domino_spiral':
        parser.error('Live caller query removal is supported by Domino Spiral')
    if args.skip_caller_collision and args.demo not in STATELESS_CALLER_DEMOS:
        parser.error('Caller query removal requires a demo that never reads caller contacts in simulation')
    if args.simulation_substeps is not None and (args.simulation_substeps<1 or args.demo not in STATELESS_CALLER_DEMOS):
        parser.error('A positive substep override requires a stateless rigid caller')
    if args.settling_substeps is not None and (args.demo != 'contacts.example_domino_spiral' or args.settling_substeps < 1):
        parser.error('A positive settling substep count requires Domino Spiral')
    from wp_vbd.newton_source import activate_newton_source,source_record
    from wp_vbd.gpu_ownership import claim_cuda
    activate_newton_source()
    ownership=claim_cuda(inference_device,ROOT)
    implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')}
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd import math3d as so3
    from wp_vbd.frame_timing import FrameTiming
    from wp_vbd.neural_cuda_graph import BackboneReplay,TemporalReplay,attention_replay_report,enable_attention_replay
    from wp_vbd.rigid_contact_scene import export_model,RigidContactScene
    from wp_vbd.rigid_contact_runtime import ContactExampleSolver
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init();wp.set_device(args.device)
    raw=args.checkpoint.read_bytes();stored=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
    config=stored['model_config'] if 'model_config' in stored else stored['config']['model']
    if args.residual_rigid_contact_phase_damping is not None:
        if not config.get('residual_optimizer'):
            parser.error('Contact-phase damping requires a residual optimizer checkpoint')
        config = {**config, 'residual_rigid_contact_phase_damping': args.residual_rigid_contact_phase_damping}
    if args.residual_rigid_overlap_onset_m is not None:
        if not config.get('residual_optimizer') or not math.isfinite(args.residual_rigid_overlap_onset_m) or args.residual_rigid_overlap_onset_m <= 0:
            parser.error('Overlap stabilization requires a residual optimizer and a positive finite distance')
        config = {**config, 'residual_rigid_overlap_onset_m': args.residual_rigid_overlap_onset_m}
    if args.execution_policy is not None:
        from wp_vbd.inference_policy import configure

        config = configure(config, args.execution_policy)
        config['inference_deterministic_algorithms'] = True
    if args.cache_rigid_kinematics is not None:
        config={**config,'inference_kinematics_cache':args.cache_rigid_kinematics}
    sampled_updates = stored.get('sampled_updates', {})
    model=MixedSolver(config).to(args.device).eval();model.load_state_dict(stored['model'])
    del stored
    precision = None
    if args.neural_precision != 'fp32':
        from wp_vbd.neural_precision import NeuralPrecision
        backbone = getattr(model.protected_response, 'hierarchy', None)
        if backbone is None or args.disable_learning:
            parser.error('BF16 rigid inference requires an enabled hierarchy')
        precision = NeuralPrecision(backbone, args.neural_precision, inference_device)
    if args.neural_graphs:
        enable_attention_replay(model)
    backbone_replay=None
    bridge = None
    if args.neural_device:
        from wp_vbd.neural_device_bridge import BackboneDeviceBridge

        backbone = model.protected_response.hierarchy
        bridge = BackboneDeviceBridge(backbone, inference_device, capture=args.backbone_graphs,
                                      allow_autocast=precision is not None)
        backbone._backbone_replay = bridge
    elif args.backbone_graphs:
        backbone=model.protected_response.hierarchy
        backbone_replay=BackboneReplay(backbone, allow_autocast=precision is not None)
        backbone._backbone_replay=backbone_replay
    temporal_replay = None
    if args.temporal_graphs:
        temporal = getattr(model.direct_response, 'temporal', None)
        if temporal is None or args.disable_learning:
            parser.error('Temporal graph replay requires an enabled temporal readout')
        temporal_replay = temporal.cuda_replay = TemporalReplay(temporal)
    fallback=None
    if args.analytic_fallback_checkpoint:
        fallback_state=torch.load(args.analytic_fallback_checkpoint,map_location='cpu',weights_only=True)
        base_config=fallback_state['model_config'] if 'model_config' in fallback_state else fallback_state['config']['model']
        fallback=MixedSolver(base_config).to(args.device).eval();fallback.load_state_dict(fallback_state['model'])
        del fallback_state
    plane_readout=None
    if args.plane_readout_checkpoint:
        from wp_vbd.rigid_plane_readout import RigidPlaneReadout
        plane_state=torch.load(args.plane_readout_checkpoint,map_location='cpu',weights_only=True)
        if plane_state.get('schema')!='rigid_plane_readout_v1':
            raise ValueError('A rigid plane readout checkpoint is required')
        plane_readout=RigidPlaneReadout().to(args.device).eval()
        plane_readout.load_state_dict(plane_state['model'])
    viewer=newton.viewer.ViewerNull(num_frames=args.frames) if args.headless else newton.viewer.ViewerGL(width=1600,height=900,vsync=False)
    example,configurations,authored_args=make_example(args.demo,reference=False,viewer=viewer)
    original_substeps=example.sim_substeps
    if args.simulation_substeps is not None:
        example.sim_substeps=args.simulation_substeps
        example.sim_dt=example.frame_dt/example.sim_substeps
    nominal_substeps, nominal_dt = example.sim_substeps, example.sim_dt
    if args.settling_substeps is not None and args.settling_substeps >= nominal_substeps:
        parser.error('Settling must use fewer substeps than the nominal frame')
    if args.skip_caller_collision and getattr(example,'solver_observables',None) is not None:
        raise ValueError('Native observables require the caller contact stream')
    original_collide=example.collision_pipeline.collide
    caller_collision_queries=0
    render_contact_queries=0
    def caller_collide(*values,**options):
        nonlocal caller_collision_queries
        if not args.skip_caller_collision:
            caller_collision_queries+=1
            return original_collide(*values,**options)
        return None
    example.collision_pipeline.collide=caller_collide
    if args.skip_caller_collision and not args.headless:
        original_log_contacts = viewer.log_contacts

        def log_contacts(contacts, state, *values, **options):
            nonlocal render_contact_queries
            if viewer.show_contacts:
                original_collide(state, contacts)
                render_contact_queries += 1
            return original_log_contacts(contacts, state, *values, **options)

        viewer.log_contacts = log_contacts
    for value,name in ((args.contact_stiffness,'shape_material_ke'),(args.contact_damping,'shape_material_kd'),(args.friction,'shape_material_mu')):
        if value is not None:
            if not np.isfinite(value) or value<0:parser.error('Contact parameters must be finite and nonnegative')
            array=getattr(example.model,name);array.assign(np.full_like(array.numpy(),value))
    def forbidden(*unused,**kwargs):raise AssertionError('Full SolverVBD forbidden in contact inference')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    values,metadata=export_model(example.model,configurations[0][1],args.demo,newton,example.sim_dt)
    metadata['repair_rigid_overlap']=args.repair_rigid_overlap
    metadata['closed_form_rigid_tangent_support']=args.closed_form_tangent_support
    metadata['packed_rigid_graph']=args.packed_rigid_graph
    metadata['packed_rigid_geometric_readout']=args.packed_rigid_geometric_readout
    metadata['compact_rigid_direct_rows']=args.compact_rigid_direct_rows
    metadata['packed_rigid_step_checks']=args.packed_rigid_step_checks
    metadata['rigid_static_support_velocity']=args.stabilize_static_support
    metadata['packed_rigid_static_support']=args.packed_static_support
    scene=RigidContactScene(values,metadata,device=args.device)
    if args.rigid_force_graphs:
        from wp_vbd.rigid_force_replay import RigidForceReplay
        scene.rigid_force_replay = RigidForceReplay()
    if args.rigid_tangent_readout_checkpoint is not None:
        from wp_vbd.rigid_tangent_readout import RigidTangentReadout
        tangent=torch.load(args.rigid_tangent_readout_checkpoint,weights_only=True,map_location='cpu')
        if tangent.get('schema')!='rigid_tangent_readout_v1':
            raise ValueError('A rigid tangent readout checkpoint is required')
        scene.rigid_tangent_readout=RigidTangentReadout().to(args.device).eval()
        scene.rigid_tangent_readout.load_state_dict(tangent['model'])
    support_readout=None
    if args.support_readout_checkpoint:
        from wp_vbd.rigid_support_readout import RigidSupportReadout
        support_state=torch.load(args.support_readout_checkpoint,weights_only=True,map_location='cpu')
        if support_state.get('schema')!='rigid_support_readout_v1':
            raise ValueError('An explicit native rigid support checkpoint is required')
        support_readout=RigidSupportReadout().to(args.device).eval()
        support_readout.load_state_dict(support_state['model'])
    solver=ContactExampleSolver(model,scene,scene.initial_state(example.model,wp),example.sim_dt,wp,newton,example.model,
                                learned=not args.disable_learning,analytic_fallback=fallback,plane_readout=plane_readout,
                                causal_history=args.causal_history,support_readout=support_readout)
    if args.collision_graph:
        solver.oracle.enable_collision_graph()
    network_calls={'shared':0,'analytic_fallback':0,'static_support_readout':0}
    def counted(key):
        def count(*unused):
            network_calls[key]+=1
        return count
    model.register_forward_hook(counted('shared'))
    if model.residual_optimizer is not None:
        network_calls['residual_iterations']=0
        model.residual_optimizer.register_forward_hook(counted('residual_iterations'))
    if fallback is not None:fallback.register_forward_hook(counted('analytic_fallback'))
    if support_readout is not None:support_readout.register_forward_hook(counted('static_support_readout'))
    if args.rigid_tangent_readout_checkpoint is not None:
        network_calls['rigid_tangent_readout']=0
        scene.rigid_tangent_readout.register_forward_hook(counted('rigid_tangent_readout'))
    example.solver=solver
    if not args.headless:
        viewer.renderer.set_title('WorldParticle | shared rigid contact | research')
        center=scene.rest_x[:scene.world].mean(0).cpu().numpy()
        viewer.set_camera(wp.vec3(*(center+np.array([.8,-.8,.6]))));viewer.camera.look_at(center)
    begin=time.perf_counter();frames=0;failure=None;final_test='NOT_RUN';trace=[]
    stream=wp.stream_from_torch(torch.cuda.current_stream()) if args.device.startswith('cuda') else None
    class Scope:
        def __enter__(self):
            self.scope=wp.ScopedStream(stream) if stream is not None else wp.ScopedDevice('cpu')
            return self.scope.__enter__()
        def __exit__(self,*values):return self.scope.__exit__(*values)
    # Record native state in the timed substep. Decode the audit coordinates
    # after timing, since they are used only when serializing the recording.
    initial_pose=wp.to_torch(example.state_0.body_q)
    initial_velocity=wp.to_torch(example.state_0.body_qd)
    capacity=1+max(0,args.frames)*example.sim_substeps
    recorded_pose=initial_pose.new_empty((capacity,*initial_pose.shape))
    recorded_velocity=initial_velocity.new_empty((capacity,*initial_velocity.shape))
    with Scope():
        recorded_pose[0].copy_(initial_pose)
        recorded_velocity[0].copy_(initial_velocity)
    physical_times = [0.]
    frame_indices = [0]
    settling_frames = 0

    def step_count():
        if args.settling_substeps is None:
            return nominal_substeps
        pose = wp.to_torch(example.state_0.body_q)
        rates = wp.to_torch(example.state_0.body_qd)
        dynamic = scene.movable[:scene.world]
        radius = scene.body_radius[:scene.world]
        up = 1. - 2. * pose[:, 3:5].square().sum(-1)
        speeds = rates[:, :3].norm(dim=-1) + radius * rates[:, 3:].norm(dim=-1)
        dt = example.frame_dt / args.settling_substeps
        settled = (up < .7071067811865476) & (dt * speeds < .75 * solver.oracle.motion_budget)
        return args.settling_substeps if bool((settled | ~dynamic).all()) else nominal_substeps

    def record(state):
        if precision is not None:
            precision.verify_physical_boundary()
        d=solver.last_diagnostic
        alpha=d.get('min_alpha_host')
        if alpha is None:alpha=float(d['min_alpha'].min())
        physical_times.append(physical_times[-1] + example.sim_dt)
        recorded_pose[solver.steps].copy_(wp.to_torch(state.body_q))
        recorded_velocity[solver.steps].copy_(wp.to_torch(state.body_qd))
        trace.append({'step':solver.steps,'contacts':d['contacts'],'minimum_separation':d['minimum_contact_normal_physical_separation'],'min_alpha':alpha,'graph_generation':scene.topology_generation,
                      'analytic_predictor_rounds':d['analytic_predictor_rounds_executed'],
                      'rigid_overlap_repair_sweeps':d.get('rigid_overlap_repair_sweeps',0),
                      'rigid_near_bound_repair_sweeps':sum(check.get('near_bound_repair_sweeps',0)
                                                         for check in d.get('direct_trial_checks') or ()),
                      'compact_rigid_direct_rows':d.get('compact_rigid_direct_rows',False),
                      'rigid_accepted_geometry_reused':d.get('rigid_accepted_geometry_reused',False),
                      'rigid_static_support_bodies':d.get('rigid_static_support_bodies',0),
                      'plane_readout_bodies':d.get('rigid_plane_readout_bodies',0),
                      'plane_impact_bodies':d.get('rigid_plane_impact_bodies',0),
                      'analytic_warm_search':d['analytic_warm_search_executed']})
        if solver.steps%50==0:print(f'substep={solver.steps} contacts={d["contacts"]} alpha={alpha:.4g}',flush=True)
    solver.on_substep=record
    profile=start_step_profile(model,args.device,args.profile) if args.profile is not None else None
    timing=FrameTiming(inference_device,live=not args.headless)
    try:
        while viewer.is_running() and frames<args.frames:
            with Scope():
                advanced=viewer.should_step()
                if advanced:
                    frame_start=timing.begin()
                    example.sim_substeps = step_count()
                    example.sim_dt = example.frame_dt / example.sim_substeps
                    solver.dt = example.sim_dt
                    example.step()
                    frames+=1
                    frame_indices.append(solver.steps)
                    settling_frames += example.sim_substeps != nominal_substeps
                if args.headless:
                    viewer.end_frame()
                else:
                    example.render()
                if advanced:
                    timing.complete(frame_start)
            if frames and frames%30==0:print(f'progress: frames={frames} steps={solver.steps} t={example.sim_time:.3f}',flush=True)
        if args.test_final:
            try:example.test_final();final_test='PASS'
            except Exception as error:final_test='FAIL: '+str(error)
        if args.screenshot and not args.headless:
            from PIL import Image
            args.screenshot.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(viewer.get_frame(render_ui=True).numpy()).save(args.screenshot)
    except Exception:
        failure=traceback.format_exc();print(failure,flush=True)
    finally:
        viewer.close()
        if profile is not None:profile.finish()
        if precision is not None:precision.close()
    pose=wp.to_torch(example.state_0.body_q).detach().cpu().tolist()
    report={'status':'FAIL' if failure or final_test.startswith('FAIL') else 'INFERENCE_EXECUTED','failure':failure,'demo':args.demo,'frames':frames,'physical_substeps':solver.steps,'physical_seconds':physical_times[-1] if args.settling_substeps is not None else solver.steps*nominal_dt,'seconds':time.perf_counter()-begin,'dt':nominal_dt,'checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'full_vbd_calls':0,'trajectory_files_read':0,'training_status':'UNTRAINED_CONTACT_TRANSFER','learning_enabled':not args.disable_learning,'test_final':final_test,'collision_queries':solver.oracle.queries,'final_body_origin_poses':pose,'trace':trace,'solver_configuration':metadata['solver_configuration'],'arguments':authored_args}
    report['implementation_sha256']=implementation
    report['frame_timing']=timing.report()
    report['physical_device'] = args.device
    if bridge is not None:
        report['neural_device_bridge'] = bridge.report()
    if precision is not None:
        report['neural_precision'] = precision.report()
    report['execution_policy']=args.execution_policy or 'checkpoint'
    report['neural_graph_replay']=attention_replay_report(model)
    if backbone_replay is not None:
        report['backbone_graph_replay']=backbone_replay.report()
    if temporal_replay is not None:
        report['temporal_graph_replay'] = temporal_replay.report()
    if args.rigid_force_graphs:
        report['rigid_force_graph_replay']=scene.rigid_force_replay.report()
    report['contact_topology_generations']=scene.topology_generation
    report['hierarchy_partition_generations']=scene.hierarchy_partition_generation
    report['analytic_fallback_attempts']=solver.analytic_fallback_attempts
    report['causal_history_commits']=solver.causal_history_commits
    report['newton_source']=source_record()
    report['caller_collision_queries']=caller_collision_queries
    report['render_contact_queries']=render_contact_queries
    report['collision_graph_captured'] = solver.oracle.collision_graph is not None
    report['network_calls']=network_calls
    report['model_architecture']=model.architecture_id
    report['substeps_per_frame']=nominal_substeps
    report['original_substeps_per_frame']=original_substeps
    if args.settling_substeps is not None:
        report.update(settling_substeps=args.settling_substeps, settling_frames=settling_frames)
    report['closed_form_tangent_support']=args.closed_form_tangent_support
    if args.rigid_tangent_readout_checkpoint is not None:
        report['rigid_tangent_readout_sha256']=hashlib.sha256(args.rigid_tangent_readout_checkpoint.read_bytes()).hexdigest()
        report['analytic_tangent_fallback_attempts']=solver.analytic_tangent_fallback_attempts
    report['packed_rigid_graph']=args.packed_rigid_graph
    report['packed_rigid_geometric_readout']=args.packed_rigid_geometric_readout
    report['stabilize_static_support']=scene.metadata['rigid_static_support_velocity']
    report['packed_static_support']=args.packed_static_support
    if args.profile is not None:report['instrumented_step_profile']=str(args.profile)
    report['inference_kinematics_cache']=config.get('inference_kinematics_cache',False)
    report['packed_rigid_step_checks']=args.packed_rigid_step_checks
    report['last_step_kinematics_cache']=getattr(model,'last_kinematics_cache',None)
    if args.support_readout_checkpoint:
        report['support_readout_checkpoint_sha256']=hashlib.sha256(args.support_readout_checkpoint.read_bytes()).hexdigest()
    if failure and solver.last_diagnostic is not None:
        rejected=solver.last_diagnostic
        def scalar_values(value):
            if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
            if isinstance(value,dict):return {k:scalar_values(v) for k,v in value.items()}
            if isinstance(value,(list,tuple)):return [scalar_values(v) for v in value]
            return value
        report['terminal_proposal_checks']=scalar_values({key:rejected[key] for key in
            ('accepted','direct_trial_checks','predictor_motion_valid','predictor_physics_domain_valid',
             'predictor_maximum_surface_travel','final_physics_domain_valid','minimum_contact_normal_physical_separation')
            if key in rejected})
    if args.plane_readout_checkpoint:
        report['plane_readout_checkpoint_sha256']=hashlib.sha256(args.plane_readout_checkpoint.read_bytes()).hexdigest()
    contact_key='rigid_contact_train_default' if args.demo=='vbd.example_vbd_rigid_rigid_contact' else args.demo.split('.')[-1].removeprefix('example_')+'_train_default'
    if sampled_updates.get(contact_key,0)>0:report['training_status']='SAMPLED_IN_SHARED_HEAD_CALIBRATION'
    report['applied_parameters']={'contact_stiffness':args.contact_stiffness,'contact_damping':args.contact_damping,'friction':args.friction}
    report['residual_rigid_contact_phase_damping'] = bool(config.get('residual_rigid_contact_phase_damping', False))
    report['residual_rigid_overlap_onset_m'] = config.get('residual_rigid_overlap_onset_m', 0.)
    trajectory_path=args.report.with_suffix('.npz');trajectory_path.parent.mkdir(parents=True,exist_ok=True)
    with Scope():
        body_pose=recorded_pose[:len(trace)+1,:scene.world].double()
        velocity=recorded_velocity[:len(trace)+1,:scene.world].double()
        q=so3.normalize(body_pose[...,3:])
        x=body_pose[...,:3]+so3.rotate(q,scene.body_com[:scene.world])
        trajectory={'x':x,'q':q,'v':velocity[...,:3],'omega':velocity[...,3:]}
        buffers = {key:value.cpu().numpy() for key,value in trajectory.items()}
        if args.settling_substeps is not None:
            buffers.update(physical_time=np.asarray(physical_times), frame_sample_indices=np.asarray(frame_indices))
        np.savez_compressed(trajectory_path, **buffers)
    if args.demo == 'contacts.example_domino_spiral' and args.test_final:
        from audit_rigid_held_rollout import toppling
        clock = buffers.get('physical_time', np.arange(len(buffers['q'])) * nominal_dt)
        report['domino_cascade'] = toppling(buffers['q'], clock)
        report['domino_cascade']['all_dominoes_reached_45_degrees'] = (
            report['domino_cascade']['contiguous_toppled'] == buffers['q'].shape[1])
    report['trajectory']={'path':str(trajectory_path),'sha256':hashlib.sha256(trajectory_path.read_bytes()).hexdigest(),'physical_substeps':len(trace)}
    report['implementation_unchanged_during_run']=all(hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest()==digest for name,digest in implementation.items())
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('status','failure','frames','physical_substeps','physical_seconds','seconds','test_final','domino_cascade')},indent=2),flush=True)
    if report['status']=='FAIL':raise SystemExit(1)


if __name__=='__main__':main()
