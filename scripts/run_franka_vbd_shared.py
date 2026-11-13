"""Run a dynamic, pure-VBD Franka/soft-body scene with the shared network.

--reference is a separate offline VBD baseline. Model mode forbids both
VBD and Featherstone execution and consumes no reference trajectory.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/plateau_review_v303/shared_trial_2478.pt')
    p.add_argument('--device', choices=('cuda:0','cpu'), default='cuda:0')
    p.add_argument('--frames', type=int, default=240)
    p.add_argument('--substeps', type=int, default=10)
    p.add_argument('--start-time', type=float, default=0., help='Independently initialize at an authored command pose; never restore teacher state')
    p.add_argument('--motion-budget',type=float,default=.003,help='Detection envelope in meters; exceeding it rejects the step')
    p.add_argument('--material-mu',type=float);p.add_argument('--material-lambda',type=float)
    p.add_argument('--arm-drive-ke',type=float,default=2000.)
    p.add_argument('--soft-asset', choices=('block','duck'), default='block')
    p.add_argument('--reference', action='store_true')
    p.add_argument('--window', action='store_true')
    p.add_argument('--diagnose', action='store_true', help='Record the first physical-step line searches without changing them')
    a = p.parse_args()
    if a.frames<1 or a.substeps<1: p.error('Positive frames/substeps required')
    if not 0<=a.start_time<=4 or not 0<a.motion_budget<float('inf'):
        p.error('Start time must be between zero and four seconds, with a finite positive motion budget')
    if any(value is not None and not 0<value<float('inf') for value in (a.material_mu,a.material_lambda,a.arm_drive_ke)):
        p.error('Material and drive stiffness must be finite and positive')
    a.output.mkdir(parents=True, exist_ok=True)
    report_path = a.output/'run.json'
    if report_path.exists(): raise FileExistsError(report_path)
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(a.device, ROOT)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    # GitPython is needed even for cached Newton assets. Keep root binary
    # packages first, appending only the existing Newton environment.
    sys.path.append('/home/oem/code/engine/newton/.venv/lib/python3.12/site-packages')
    from wp_vbd.franka_vbd_scene import build, controller
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.gpu_budget import GpuBudget
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    budget = GpuBudget(a.device, 18.)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init(); wp.set_device(a.device)
    if a.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    original_vbd = newton.solvers.SolverVBD
    overrides = dict(iterations=10, integrate_with_external_rigid_solver=False, particle_enable_self_contact=False,
                     rigid_joint_linear_ke=1e5, rigid_joint_angular_ke=1e5,
                     rigid_joint_linear_kd=0., rigid_joint_angular_kd=0.)
    bound = inspect.signature(original_vbd).bind(None, **overrides); bound.apply_defaults()
    configuration = {k:v for k,v in bound.arguments.items() if k not in ('model','collision_pipeline')}
    calls = {'vbd_construct':0, 'vbd_step':0, 'featherstone_construct':0, 'featherstone_step':0}
    def forbidden(kind):
        def fail(*unused, **kwargs):
            calls[kind] += 1
            raise AssertionError('Forbidden solver in shared-network inference: '+kind)
        return fail
    newton.solvers.SolverFeatherstone.__init__ = forbidden('featherstone_construct')
    newton.solvers.SolverFeatherstone.step = forbidden('featherstone_step')
    if not a.reference:
        original_vbd.__init__ = forbidden('vbd_construct'); original_vbd.step = forbidden('vbd_step')
    begin = time.perf_counter(); e = build(wp, newton, device=a.device, soft_asset=a.soft_asset, substeps=a.substeps, start_time=a.start_time,
                                           material_mu=a.material_mu,material_lambda=a.material_lambda,arm_drive_ke=a.arm_drive_ke)
    source_files=[ROOT/'src/wp_vbd'/name for name in ('franka_vbd_scene.py','surface_mesh_filter.py','soft_surface_ports.py',
                   'surface_contact_rows.py','surface_joint_scene.py','surface_joint_system.py','surface_joint_runtime.py',
                   'rigid_contact_solver.py','mixed_contact_runtime.py')]
    implementation={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [Path(__file__),*source_files]}
    checkpoint_sha = None; checkpoint_step = None
    if a.reference:
        pipeline = newton.CollisionPipeline(e.model, deterministic=True, enable_rigid_soft_full_surface_contact=True)
        contacts = pipeline.contacts(); solver = original_vbd(e.model, **overrides)
        scene = None; network = None
    else:
        checkpoint_sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
        stored = torch.load(a.checkpoint, map_location=a.device, weights_only=True)
        checkpoint_step = stored['step']
        network = MixedSolver(stored['config']['model']).to(a.device).eval()
        network.load_state_dict(stored['model'])
        scene = export_model(e.model, configuration, 'research.franka_vbd_'+a.soft_asset, newton, e.sim_dt, a.device)
        scene.metadata['detection_motion_budget']=a.motion_budget
        scene.metadata['bounded_motion_forecast_target_only']=True
        solver = SurfaceJointExampleSolver(network, scene, e.sim_dt, wp, newton, e.model, e.state_0)
    if a.diagnose and network:
        from wp_vbd import rigid_contact_solver as algorithm, surface_joint_system as physics
        from wp_vbd.mimic_constraint import rows as mimic_rows
        choose_original=algorithm.choose;retract_original=physics.retract;merit_original=physics.merit
        probes=[]
        def inspected_choose(*args,**kwargs):
            if solver.steps:return choose_original(*args,**kwargs)
            row={'search':len(probes),'evaluations':[],'retractions':[]}
            if len(probes)==1:
                from wp_vbd.data import State
                from wp_vbd import math3d as so3
                s,current,start,update,tx,tq,context,frozen=args[:8]
                with torch.enable_grad():
                    delta=torch.zeros_like(update,requires_grad=True)
                    trial=State(current.x+delta[...,:3],so3.multiply(so3.exp(delta[...,3:]),current.q),current.v,current.omega)
                    gradient,=torch.autograd.grad(merit_original(s,trial,start,tx,tq,context,frozen).sum(),delta)
                assembled,metric,_=physics.system(s,current,start,tx,tq,context)
                row['merit_gradient_residual_max_error']=float((gradient*s.dof-assembled).abs().max())
                row['merit_gradient_dot_update']=float((gradient*update).sum())
                row['assembled_dot_update']=float((assembled*update).sum())
                from wp_vbd.protected_response import metric_action
                row['actual_direction_metric_curvature']=float((update*metric_action(metric,update)).sum())
            def inspected_merit(*arguments,**options):
                value=merit_original(*arguments,**options)
                n=e.model.particle_count
                evaluated=physics.joints.joint_rows(arguments[0],arguments[1],arguments[5])
                row['evaluations'].append({'robot':float(value[:,n:n+e.model.body_count].sum()),'soft':float(value[:,:n].sum()),
                                          'joint_energy':evaluated['energy'].tolist()})
                return value
            def inspected_retract(s,state):
                before=mimic_rows(s,state).value
                result,valid=retract_original(s,state)
                row['retractions'].append({'valid':valid.tolist(),'before_mimic':before.tolist(),'after_mimic':mimic_rows(s,result).value.tolist()})
                return result,valid
            physics.merit=inspected_merit;physics.retract=inspected_retract
            try:return choose_original(*args,**kwargs)
            finally:
                physics.merit=merit_original;physics.retract=retract_original;probes.append(row)
                (a.output/'line_search_diagnostic.json').write_text(json.dumps(probes,indent=2)+'\n')
        algorithm.choose=inspected_choose
    print(json.dumps({'event':'initialized','particle_count':e.model.particle_count, 'tet_count':e.model.tet_count,
                      'body_count':e.model.body_count,'joint_count':e.model.joint_count,
                      'mimic_count':int((e.model.joint_mimic_joint.numpy()>=0).sum()),
                      'sdf_shapes':int((e.model._shape_sdf_index.numpy()>=0).sum()),
                      'device':a.device,'physics_device':str(e.model.device),'dt':e.sim_dt,
                      'initialization_seconds':time.perf_counter()-begin}), flush=True)
    viewer = newton.viewer.ViewerGL(width=1600,height=900,vsync=False) if a.window else None
    if viewer:
        viewer.set_model(e.model); viewer.set_camera(wp.vec3(.65,-1.15,.80),-22.,140.)
    particle=[]; body=[]; times=[]; phases=[]; steps=0; frames=0; failure=None
    max_contacts={'rigid':0,'soft':0}; nn_calls=0
    if network:
        def count_nn(*unused):
            nonlocal nn_calls
            nn_calls+=1
        hook=network.protected_response.hierarchy.register_forward_hook(count_nn)
    def record():
        particle.append(e.state_0.particle_q.numpy().copy())
        body.append(e.state_0.body_q.numpy().copy()); times.append(steps*e.sim_dt)
    record(); initial_particle=particle[0].copy(); initial_body=body[0].copy()
    run_start=time.perf_counter()
    def write(status):
        out={'status':status,'mode':'offline_vbd_reference' if a.reference else 'shared_network_inference',
             'scene':'research.franka_vbd_'+a.soft_asset,'source_robot':'fr3_franka_hand.urdf',
             'official_unchanged_demo':False,'robot_dynamics':'single VBD baseline' if a.reference else 'shared neural/physical response',
             'checkpoint':str(a.checkpoint) if network else None,'checkpoint_sha256':checkpoint_sha,'checkpoint_step':checkpoint_step,
             'device':a.device,'physics_device':str(e.model.device),'physical_dt':e.sim_dt,'frame_dt':e.frame_dt,
             'initial_command_time':a.start_time,'independent_undeformed_soft_initialization':True,
             'requested_window_completed':frames==a.frames,
             'full_authored_timeline_recorded':frames==a.frames and a.start_time==0 and steps*e.sim_dt>=4.-1e-9,
             'detection_motion_budget':a.motion_budget if network else None,
             'frames_completed':frames,'frames_requested':a.frames,'physical_substeps':steps,'physical_seconds':steps*e.sim_dt,
             'particle_count':e.model.particle_count,'tet_count':e.model.tet_count,'body_count':e.model.body_count,'joint_count':e.model.joint_count,
             'ideal_mimic_count':int((e.model.joint_mimic_joint.numpy()>=0).sum()),
             'forbidden_solver_calls':calls,'teacher_trajectory_reads':0,'new_optimizer_updates':0,
             'reference_vbd_steps':steps if a.reference else 0,
             'initial_joint_positions':e.model.joint_q.numpy().tolist(),
             'physical_parameters':{'tet_material':e.model.tet_materials.numpy()[0].tolist(),
                  'arm_drive_ke':a.arm_drive_ke,'soft_contact_ke':e.model.soft_contact_ke,'soft_contact_kd':e.model.soft_contact_kd,
                  'soft_contact_mu':e.model.soft_contact_mu,'shape_friction':e.model.shape_material_mu.numpy().tolist()},
             'implementation_sha256':implementation,
             'max_contact_counts':max_contacts,'nn_backbone_calls':nn_calls,'failure':failure,
             'wall_seconds':time.perf_counter()-run_start,'gpu_budget':budget.report(),
             'scope':'New dynamic grasp test; original URDF/inertia/collision geometry, native per-configuration mesh force filtering, low-resolution elastic block or original duck. IK produces drive targets only. No trained-demo or realtime claim.'}
        if network and solver.last_diagnostic:
            out['last_diagnostic']={k:(v.detach().cpu().tolist() if isinstance(v,torch.Tensor) else v) for k,v in solver.last_diagnostic.items() if k not in ('iterations','rejected_physical_step','contact_repair_supervision')}
        if particle:
            out['soft_center_lift_m']=float((particle[-1]-initial_particle).mean(0)[2])
            out['body_origin_max_motion_m']=float(np.linalg.norm(body[-1][:,:3]-initial_body[:,:3],axis=-1).max())
            tet=e.model.tet_indices.numpy()
            if len(tet):
                def determinants(position):
                    points=position[tet]
                    return np.linalg.det((points[:,1:]-points[:,:1]).astype(np.float64))
                jacobian=determinants(particle[-1])/determinants(initial_particle)
                out['final_tet_volume_ratio_min']=float(jacobian.min())
                out['final_tet_volume_ratio_max']=float(jacobian.max())
            from wp_vbd.franka_vbd_scene import command
            tool=body[-1][e.helper.endeffector_id].astype(np.float64)
            q=tool[3:]/np.linalg.norm(tool[3:]);offset=np.array([0.,0.,.22])
            point=tool[:3]+offset+2*np.cross(q[:3],np.cross(q[:3],offset)+q[3]*offset)
            target_z,_,_=command(a.start_time+max(0,frames-1)*e.frame_dt)
            target=np.array([-.005,-.5,target_z])
            out.update(actual_tool_position=point.tolist(),commanded_tool_position=target.tolist(),
                       tool_position_error_m=float(np.linalg.norm(point-target)))
        report_path.write_text(json.dumps(out,indent=2,default=str)+'\n')
    write('RUNNING')
    try:
        with torch.no_grad():
            for frame in range(a.frames):
                phase=controller(e,a.start_time+frame*e.frame_dt,wp); phases.append(phase)
                for sub in range(e.sim_substeps):
                    e.state_0.clear_forces(); e.state_1.clear_forces()
                    if a.reference:
                        pipeline.collide(e.state_0,contacts)
                        solver.step(e.state_0,e.state_1,e.control,contacts,e.sim_dt)
                        for name in ('particle_q','particle_qd','body_q','body_qd'):
                            if not bool(torch.isfinite(wp.to_torch(getattr(e.state_1,name))).all()):
                                raise FloatingPointError(f'Offline VBD baseline produced nonfinite {name} at substep {steps}')
                    else:
                        solver.step(e.state_0,e.state_1,e.control,None,e.sim_dt)
                        c=scene.candidates
                        max_contacts['rigid']=max(max_contacts['rigid'],c.rigid_count)
                        max_contacts['soft']=max(max_contacts['soft'],len(c.soft.shape))
                    e.state_0,e.state_1=e.state_1,e.state_0; steps+=1
                frames+=1; record(); budget.observe()
                write('RUNNING')
                if viewer:
                    viewer.begin_frame(steps*e.sim_dt);viewer.log_state(e.state_0);viewer.end_frame()
                    if not viewer.is_running():break
                if frames%10==0 or frames==1:
                    write('RUNNING');print(json.dumps({'event':'progress','frames':frames,'physical_seconds':steps*e.sim_dt,
                                                     'phase':phase,'wall_seconds':time.perf_counter()-run_start}),flush=True)
    except Exception:
        failure=traceback.format_exc(); print(failure,flush=True)
        if scene is not None and hasattr(scene,'candidates'):
            max_contacts['rigid']=max(max_contacts['rigid'],scene.candidates.rigid_count)
            max_contacts['soft']=max(max_contacts['soft'],len(scene.candidates.soft.shape))
        if steps*e.sim_dt>times[-1]+1e-12: record()
    finally:
        budget.observe(force=True)
        if viewer:viewer.close()
        np.savez_compressed(a.output/'trajectory.npz',particle_position=np.asarray(particle),body_pose=np.asarray(body),
                            physical_time=np.asarray(times),phase=np.asarray(phases),faces=e.model.tri_indices.numpy(),
                            tets=e.model.tet_indices.numpy(),particle_rest=initial_particle)
        write('FAILED' if failure else 'COMPLETE' if frames==a.frames else 'INTERRUPTED')
        print(report_path,flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
