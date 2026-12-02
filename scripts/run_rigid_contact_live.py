"""Research rigid-contact native viewer; geometry queries, no full VBD inference."""
import argparse
import hashlib
import io
import json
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
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--skip-caller-collision',action='store_true',
                        help='Omit the duplicate viewer-side rigid query for a headless recording')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--disable-learning',action='store_true')
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--profile',type=Path,
                        help='Save inclusive rigid substep timing ranges from an instrumented run')
    parser.add_argument('--test-final',action='store_true')
    parser.add_argument('--contact-stiffness',type=float,help='Override all shape contact ke before constructing the research scene')
    parser.add_argument('--contact-damping',type=float,help='Override all shape contact kd')
    parser.add_argument('--friction',type=float,help='Override all shape mu; pair coefficients use the original geometric mean')
    parser.add_argument('--screenshot',type=Path)
    args=parser.parse_args()
    if args.rigid_tangent_readout_checkpoint is not None and args.closed_form_tangent_support:
        parser.error('Select one tangent support operator')
    if args.profile is not None and args.profile.resolve() in (args.report.resolve(),args.report.with_suffix('.npz').resolve()):
        parser.error('Profiling, report and trajectory output paths must be distinct')
    if args.packed_static_support is None:
        args.packed_static_support=args.stabilize_static_support
    if args.skip_caller_collision and not args.headless:
        parser.error('Skipping the caller collision query requires a headless viewer')
    if args.skip_caller_collision and args.demo not in STATELESS_CALLER_DEMOS:
        parser.error('Caller query removal requires a demo that never reads caller contacts in simulation')
    if args.simulation_substeps is not None and (args.simulation_substeps<1 or args.demo not in STATELESS_CALLER_DEMOS):
        parser.error('A positive substep override requires a stateless rigid caller')
    from wp_vbd.newton_source import activate_newton_source,source_record
    from wp_vbd.gpu_ownership import claim_cuda
    activate_newton_source()
    ownership=claim_cuda(args.device,ROOT)
    implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')}
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.rigid_contact_scene import export_model,RigidContactScene
    from wp_vbd.rigid_contact_runtime import ContactExampleSolver
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init();wp.set_device(args.device)
    raw=args.checkpoint.read_bytes();stored=torch.load(io.BytesIO(raw),weights_only=True,map_location=args.device)
    config=stored['model_config'] if 'model_config' in stored else stored['config']['model']
    if args.cache_rigid_kinematics is not None:
        config={**config,'inference_kinematics_cache':args.cache_rigid_kinematics}
    model=MixedSolver(config).to(args.device).eval();model.load_state_dict(stored['model'])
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
    if args.skip_caller_collision and getattr(example,'solver_observables',None) is not None:
        raise ValueError('Native observables require the caller contact stream')
    original_collide=example.collision_pipeline.collide
    caller_collision_queries=0
    def caller_collide(*values,**options):
        nonlocal caller_collision_queries
        if not args.skip_caller_collision:
            caller_collision_queries+=1
            return original_collide(*values,**options)
        return None
    example.collision_pipeline.collide=caller_collide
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
    network_calls={'shared':0,'analytic_fallback':0,'static_support_readout':0}
    def counted(key):
        def count(*unused):
            network_calls[key]+=1
        return count
    model.register_forward_hook(counted('shared'))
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
    trajectory=[solver.read(example.state_0).detach()]
    stream=wp.stream_from_torch(torch.cuda.current_stream()) if args.device.startswith('cuda') else None
    class Scope:
        def __enter__(self):
            self.scope=wp.ScopedStream(stream) if stream is not None else wp.ScopedDevice('cpu')
            return self.scope.__enter__()
        def __exit__(self,*values):return self.scope.__exit__(*values)
    def record(state):
        d=solver.last_diagnostic
        alpha=d.get('min_alpha_host')
        if alpha is None:alpha=float(d['min_alpha'].min())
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
        trajectory.append(solver.read(state).detach())
        if solver.steps%50==0:print(f'substep={solver.steps} contacts={d["contacts"]} alpha={alpha:.4g}',flush=True)
    solver.on_substep=record
    profile=start_step_profile(model,args.device,args.profile) if args.profile is not None else None
    try:
        while viewer.is_running() and frames<args.frames:
            with Scope():
                if viewer.should_step():example.step();frames+=1
                example.render()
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
    pose=wp.to_torch(example.state_0.body_q).detach().cpu().tolist()
    report={'status':'FAIL' if failure or final_test.startswith('FAIL') else 'INFERENCE_EXECUTED','failure':failure,'demo':args.demo,'frames':frames,'physical_substeps':solver.steps,'physical_seconds':solver.steps*example.sim_dt,'seconds':time.perf_counter()-begin,'dt':example.sim_dt,'checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'full_vbd_calls':0,'trajectory_files_read':0,'training_status':'UNTRAINED_CONTACT_TRANSFER','learning_enabled':not args.disable_learning,'test_final':final_test,'collision_queries':solver.oracle.queries,'final_body_origin_poses':pose,'trace':trace,'solver_configuration':metadata['solver_configuration'],'arguments':authored_args}
    report['implementation_sha256']=implementation
    report['analytic_fallback_attempts']=solver.analytic_fallback_attempts
    report['causal_history_commits']=solver.causal_history_commits
    report['newton_source']=source_record()
    report['caller_collision_queries']=caller_collision_queries
    report['network_calls']=network_calls
    report['substeps_per_frame']=example.sim_substeps
    report['original_substeps_per_frame']=original_substeps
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
    if stored.get('sampled_updates',{}).get(contact_key,0)>0:report['training_status']='SAMPLED_IN_SHARED_HEAD_CALIBRATION'
    report['applied_parameters']={'contact_stiffness':args.contact_stiffness,'contact_damping':args.contact_damping,'friction':args.friction}
    trajectory_path=args.report.with_suffix('.npz');trajectory_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(trajectory_path,**{key:np.stack([getattr(s,key)[0,:scene.world].cpu().numpy() for s in trajectory]) for key in ('x','q','v','omega')})
    report['trajectory']={'path':str(trajectory_path),'sha256':hashlib.sha256(trajectory_path.read_bytes()).hexdigest(),'physical_substeps':len(trajectory)-1}
    report['implementation_unchanged_during_run']=all(hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest()==digest for name,digest in implementation.items())
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('status','failure','frames','physical_substeps','physical_seconds','seconds','test_final')},indent=2),flush=True)
    if report['status']=='FAIL':raise SystemExit(1)


if __name__=='__main__':main()
