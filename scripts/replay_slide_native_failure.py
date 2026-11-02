"""Restore the archived autonomous slide state and reconstruct its command."""
import argparse
import functools
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--implementation-root',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--trace-decisions',action='store_true',help='Observe the original merit, direction and acceptance tests without changing their result')
    args=parser.parse_args()
    if args.report.exists() or args.snapshot.exists():raise FileExistsError('Preserve existing replay evidence')
    implementation=args.implementation_root.resolve();baseline=json.loads(args.baseline.read_text())
    assert baseline['demo']=='cable.example_cable_cross_slide_table' and baseline['status']=='MODEL_FAILED'
    assert sha(args.checkpoint)==baseline['checkpoint_sha256']
    expected=baseline['implementation_sha256']
    assert all(sha(implementation/'src/wp_vbd'/name)==digest for name,digest in expected.items()),'Original implementation differs'
    assert sha(implementation/'scripts/run_rod_contact_live.py')==baseline['runner_sha256']
    implementation_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=implementation,text=True).strip()
    sys.path[:0]=[str(implementation/'src'),'/home/oem/code/engine/newton']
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
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original=newton.solvers.SolverVBD.__init__;forbidden_calls={'construct':0,'step':0}
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):
        forbidden_calls['construct']+=1;raise AssertionError('Full VBD forbidden in autonomous failure replay')
    def forbidden_step(*unused,**kwargs):
        forbidden_calls['step']+=1;raise AssertionError('Full VBD forbidden in autonomous failure replay')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    example,solvers,_=make_example(baseline['demo'],reference=False,preserve_defaults=True)
    source=importlib.import_module('newton.examples.'+baseline['demo'])
    assert len(solvers)==1 and not example.graph
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    config=dict(stored['config']['model']);config.update(baseline['runtime_model_config_overrides'])
    network=MixedSolver(config).eval();network.load_state_dict(stored['model'])
    asset=example.model;dt=example.sim_dt;count=baseline['physical_substeps']
    scene=export_model(asset,solvers[0][1],baseline['demo'],newton,dt,'cpu',contact_policy=authored_policy(example))
    with np.load(args.archive,allow_pickle=False) as saved:
        assert int(saved['physical_substep'][-1])==count
        pose=saved['body_pose'][-1].copy();velocity=saved['body_velocity'][-1].copy()
        history={name.removeprefix('final_history__'):torch.as_tensor(saved[name].copy())
                 for name in saved.files if name.startswith('final_history__')}
    example.state_0.body_q.assign(pose);example.state_0.body_qd.assign(velocity)
    example.state_1.body_q.assign(pose);example.state_1.body_qd.assign(velocity)
    solver=RodJointExampleSolver(network,scene,example.state_0,dt,wp,newton,asset)
    solver.history=history;solver.steps=count
    # Reproduce every float32 addition rather than computing count*dt. The
    # authored kernel's clock is independent of dynamics and viewer diagrams.
    for _ in range(count-1):wp.launch(source.advance_time,dim=1,inputs=[example.sim_time_wp,dt],device='cpu')
    pins=scene.prescribed_ids.cpu().numpy()
    def command():
        wp.launch(source.drive_input_pulleys,dim=example.kinematic_body_indices.shape[0],inputs=[
            example.sim_time_wp,example.kinematic_body_indices,example.kinematic_body_base_xforms,
            example.input_drive_radius,example.input_pulley_angles,example.target_table_xy,
            example.state_0.body_q,example.state_1.body_q],device='cpu')
    command()
    assert np.array_equal(example.state_0.body_q.numpy()[pins],pose[pins]),'Rebuilt prior controller phase differs from archived prescribed poses'
    wp.launch(source.advance_time,dim=1,inputs=[example.sim_time_wp,dt],device='cpu')
    command();example.state_0.clear_forces();example.viewer.apply_forces(example.state_0)
    example.sim_time=0.
    for _ in range(baseline['frames']):example.sim_time+=example.frame_dt
    solver.refresh(example.control);start=solver.read(example.state_0)
    snapshot={name:getattr(start,name).detach().cpu().numpy() for name in ('x','q','v','omega')}
    snapshot.update({'history__'+name:value.detach().cpu().numpy() for name,value in start.history.items()})
    snapshot.update({'native_body_pose':example.state_0.body_q.numpy(),'native_body_velocity':example.state_0.body_qd.numpy(),
        'native_body_force':example.state_0.body_f.numpy(),'controller_time_float32':example.sim_time_wp.numpy(),
        'viewer_frame_time_float64':np.asarray(example.sim_time),'accepted_steps':np.asarray(count)})
    for name in ('joint_target_q','joint_target_qd','joint_f'):
        snapshot['control__'+name]=getattr(example.control,name).numpy()
    args.snapshot.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.snapshot,**snapshot)
    traces=[]
    if args.trace_decisions:
        from types import SimpleNamespace
        from wp_vbd import rigid_contact_solver as stepper,rod_joint_system as physics
        from wp_vbd import rigid_contact_system as contacts,general_joint_system as joints
        choose_original=stepper.choose;energy_original=physics.merit;path_original=physics.path_feasible
        motion_original=solver.oracle.motion;active_trace=[]
        bound_path=ROOT/'src/wp_vbd/contact_activation_bound.py'
        bound_module=None
        if bound_path.exists():
            bound_spec=importlib.util.spec_from_file_location('activation_bound_probe',bound_path)
            bound_module=importlib.util.module_from_spec(bound_spec);bound_spec.loader.exec_module(bound_module)
        def observed_merit(scene,state,start,tx,tq,context,frozen):
            value=energy_original(scene,state,start,tx,tq,context,frozen)
            if active_trace:
                with torch.no_grad():
                    contact_energy=contacts.merit(scene,state,start,tx,tq,context,frozen)
                    contact_only=contacts.merit(scene,state,start,tx,tq,context,frozen,include_inertia=False)
                    rod_energy=physics.rod.merit(scene,state,start,tx,tq,context,frozen)
                    joint_energy=joints.joint_energy(scene,state,context,frozen_bound=frozen['joint_rows']['bound_lower'])
                    coordinate=scene.joint_coordinates(state,context.previous_angle,jacobian=False)
                    raw=context.contacts.geometry(scene,state)[-1]
                    effective=torch.where(raw<0,raw,raw-scene.metadata['contact_alpha']*context.depth0)
                    normal_energy=.5*context.contacts.material[None]*effective.clamp_min(0).square()
                    newly_active=(raw>0)&~frozen['active']
                active_trace[-1]['energy_samples'].append({'total':float(value.sum()),
                    'inertia_and_contact':float(contact_energy.sum()),'rod':float((rod_energy-contact_energy).sum()),
                    'inertia':float((contact_energy-contact_only).sum()),'contact':float(contact_only.sum()),
                    'normal_contact':float(normal_energy.sum()),'friction_and_contact_damping':float(contact_only.sum()-normal_energy.sum()),
                    'newly_active_contact_rows':int(newly_active.sum()),
                    'newly_active_contact_normal_energy':float((normal_energy*newly_active).sum()),
                    'finite_joint':float(joint_energy.sum()),'per_joint_energy':joint_energy[0].tolist(),
                    'joint_axis_coordinates':coordinate.axis[0].tolist(),'joint_structural_coordinates':coordinate.structural[0].tolist()})
            return value
        def observed_motion(start,trial):
            result=motion_original(start,trial)
            if active_trace:active_trace[-1]['motion_samples'].append({'valid':result[0].tolist(),'maximum_surface_travel':float(result[1].max())})
            return result
        def observed_path(scene,start,trial):
            result=path_original(scene,start,trial)
            if active_trace:active_trace[-1]['path_samples'].append(result.tolist())
            return result
        def observed_choose(scene,current,start,update,tx,tq,context,frozen,alphas,*,physics=None,**choose_options):
            record={'call':len(traces),'alphas':list(alphas),'energy_samples':[],'motion_samples':[],'path_samples':[]}
            # Evaluate a directional derivative on a separate scene/context.
            # These probes publish no state or duals into the original call.
            detached=type(scene).__new__(type(scene));vars(detached).update(vars(scene))
            separate=SimpleNamespace(**vars(context))
            with torch.enable_grad():
                delta=torch.zeros_like(update,requires_grad=True)
                trial=stepper.move(detached,current,delta,torch.ones_like(current.x[...,0]))
                objective=energy_original(detached,trial,start,tx,tq,separate,frozen).sum()
                gradient=torch.autograd.grad(objective,delta,create_graph=True)[0]
                curvature=torch.autograd.grad((gradient*update).sum(),delta)[0]
            residual,metric,_=physics.system(detached,current,start,tx,tq,separate)
            from wp_vbd.protected_response import metric_action
            metric_curvature=float((update*metric_action(metric,update)).sum())
            exact_curvature=float((curvature*update).sum())
            secants=[]
            for epsilon in (1e-3,1e-4):
                directional=[]
                for sign in (-1.,1.):
                    with torch.enable_grad():
                        probe=(update*sign*epsilon).detach().requires_grad_()
                        state=stepper.move(detached,current,probe,torch.ones_like(current.x[...,0]))
                        value=energy_original(detached,state,start,tx,tq,separate,frozen).sum()
                        derivative=torch.autograd.grad(value,probe)[0]
                    directional.append(float((derivative*update).sum()))
                secants.append({'epsilon':epsilon,'central_gradient_secant':(directional[1]-directional[0])/(2*epsilon)})
            difference=(gradient-residual).abs();flat=int(difference.argmax())
            record.update(merit_gradient_dot_update=float((gradient*update).sum()),
                physical_residual_dot_update=float((residual*update).sum()),
                exact_merit_directional_curvature=exact_curvature if math.isfinite(exact_curvature) else None,
                double_backward_finite=math.isfinite(exact_curvature),directional_gradient_secants=secants,
                positive_metric_directional_curvature=metric_curvature,
                merit_gradient_physical_residual_max_difference=float(difference.max()),
                gradient_residual_largest_difference_body=(flat//6)%scene.n,
                merit_gradient_norm=float(gradient.norm()),physical_residual_norm=float(residual.norm()))
            if bound_module is not None:
                with torch.no_grad():
                    c=context.contacts;motion=update*scene.dof
                    _,_,skeleton,_,raw=c.geometry(scene,current)
                    arm=skeleton-current.x[:,c.owners]
                    jacobian=torch.einsum('ri,brsij->brsj',c.normal,frozen['relative_skeleton_jacobian'])
                    linear=-(jacobian*motion[:,c.owners]).sum((-1,-2))
                    remainder=.5*(arm.norm(dim=-1)*motion[:,c.owners,3:].square().sum(-1)).sum(-1)
                    added=bound_module.normal_activation_curvature(raw,linear,remainder,
                        scene.metadata['contact_alpha']*context.depth0,c.material[None])
                    denominator=metric_curvature+float(added.sum())
                    descent=-float((residual*motion).sum())
                    cap=min(1.,descent/max(denominator,1e-300)) if descent>0 else 0.
                    trial=stepper.move(scene,current,motion*cap,torch.ones_like(current.x[...,0]))
                    trial,retract_valid=physics.retract(scene,trial)
                    path_valid=path_original(scene,current,trial);motion_valid,_=motion_original(start,trial)
                    before=energy_original(scene,current,start,tx,tq,context,frozen)
                    after=energy_original(scene,trial,start,tx,tq,context,frozen)
                    full=stepper.move(scene,current,motion,torch.ones_like(current.x[...,0]))
                    _,travel=motion_original(current,full)
                    group_options={'metric_active':frozen['topology_active']} if 'topology_active' in frozen else {}
                    groups=physics.acceptance_groups(scene,c,frozen['raw_depth'],travel,**group_options)
                    group_records=[]
                    for ids in groups:
                        old=float(before[:,ids].sum());new=float(after[:,ids].sum())
                        group_records.append({'mobile_entities':int(scene.movable[ids].sum()),'before':old,'after':new,
                            'within_original_energy_tolerance':new<=old+1e-12+abs(old)*1e-7})
                record['activation_bound_probe']={'module_sha256':sha(bound_path),'additional_normal_curvature':float(added.sum()),
                    'global_diagnostic_scale':cap,'material_path_and_motion_valid':bool((retract_valid&path_valid&motion_valid).all()),
                    'acceptance_groups':group_records,'all_groups_within_original_energy_tolerance':all(g['within_original_energy_tolerance'] for g in group_records),
                    'scope':'Read-only analytic scaled candidate using existing residual/metric and complete original packet. The actual call still uses its original update and must reproduce the original failure. This global diagnostic scale is not a solver implementation.'}
            traces.append(record);active_trace.append(record)
            try:result=choose_original(scene,current,start,update,tx,tq,context,frozen,alphas,physics=physics,**choose_options)
            finally:active_trace.pop()
            record.update(selected_mobile_count=int((result[1]&scene.movable).sum()),
                          used_scales=result[2][0,scene.movable].tolist())
            return result
        stepper.choose=observed_choose;physics.merit=observed_merit
        physics.path_feasible=observed_path;solver.oracle.motion=observed_motion
    previous={name:value.clone() for name,value in solver.history.items()}
    before_out=example.state_1.body_q.numpy().copy();before_velocity=example.state_1.body_qd.numpy().copy()
    failure=None
    try:solver.step(example.state_0,example.state_1,example.control,example.contacts,dt)
    except RuntimeError as error:failure=str(error)
    assert failure is not None and failure==baseline['failure'],'Failure differs; reconstructed input is not an exact replay'
    assert solver.steps==count and all(torch.equal(value,solver.history[name]) for name,value in previous.items())
    assert np.array_equal(before_out,example.state_1.body_q.numpy()) and np.array_equal(before_velocity,example.state_1.body_qd.numpy())
    assert forbidden_calls=={'construct':0,'step':0}
    result={'status':'ARCHIVED_SLIDE_AUTONOMOUS_FAILURE_REPLAY_EXACT','implementation_root':str(implementation),
        'implementation_commit':implementation_commit,'implementation_module_hashes_match_original_report':True,
        'baseline':str(args.baseline),'baseline_sha256':sha(args.baseline),'archive_sha256':sha(args.archive),
        'checkpoint_sha256':sha(args.checkpoint),'snapshot':str(args.snapshot),'snapshot_sha256':sha(args.snapshot),
        'controller_prior_prescribed_pose_matches_archive_bitexact':True,'controller_clock_float32':float(example.sim_time_wp.numpy()[0]),
        'accepted_steps':count,'replayed_failure_string_exact':True,'failure':failure,
        'accepted_history_and_native_output_unchanged_on_rejection':True,'native_body_force_max':float(np.abs(snapshot['native_body_force']).max()),
        'full_vbd_calls':forbidden_calls,'teacher_trajectory_reads':0,'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':sha(Path(__file__)),'scope':'Exact reconstruction of one failed autonomous call from its existing accepted-state archive and authored controller. No VBD/teacher or replay of preceding dynamics; this is failure evidence, not a long-task pass.'}
    if traces:result['decision_trace']=traces
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='failure'},indent=2))


if __name__=='__main__':main()
