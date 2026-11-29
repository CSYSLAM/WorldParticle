"""Matched pure-VBD and shared-model hanging-cloth twist/untwist demo."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'.local/p0/torchinductor'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('vbd','model'),default='model')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--parameters',type=Path,help='JSON dictionary of cloth_twist_scene.build parameters')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--frames',type=int)
    p.add_argument('--iterations',type=int,default=40);p.add_argument('--refinement',type=int,default=4)
    p.add_argument('--substeps',type=int,default=3);p.add_argument('--window',action='store_true')
    p.add_argument('--self-contact',action=argparse.BooleanOptionalAction,default=True)
    a=p.parse_args()
    if a.output.exists():p.error('New output directory required')
    if a.mode=='model' and not a.checkpoint:p.error('Model inference requires --checkpoint')
    if min(a.substeps,a.iterations,a.refinement)<1 or a.refinement%2:p.error('Positive budgets and even native refinement required')
    from wp_vbd.newton_source import activate_newton_source,source_record
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda('cuda:0',ROOT)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.cloth_twist_scene import build,command,phase
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    e=build(wp,newton,**(json.loads(a.parameters.read_text()) if a.parameters else {}))
    frames=a.frames or round(e.duration*60);h=1/(60*a.substeps);count=frames*a.substeps
    options=dict(iterations=a.iterations,integrate_with_external_rigid_solver=False,particle_enable_self_contact=a.self_contact,
        rigid_joint_linear_ke=1e5,rigid_joint_angular_ke=1e5,rigid_joint_linear_kd=0.,rigid_joint_angular_kd=0.)
    if a.self_contact:options.update(particle_self_contact_margin=.002,particle_self_contact_gap=.0015,
        particle_vertex_contact_buffer_size=64,particle_edge_contact_buffer_size=128)
    sig=inspect.signature(newton.solvers.SolverVBD).bind(None,**options);sig.apply_defaults()
    cfg={k:v for k,v in sig.arguments.items() if k not in ('model','collision_pipeline')}
    a.output.mkdir(parents=True)
    began=time.perf_counter();forbidden=dict(vbd_construct=0,vbd_step=0,featherstone_construct=0,featherstone_step=0)
    result=dict(status='RUNNING',scene='research.cloth_twist',mode='continuous_pure_vbd_teacher' if a.mode=='vbd' else 'shared_network_inference',
        device='cuda:0',parameters=e.parameters,physical_parameters=e.parameters,solver_configuration=cfg,
        newton_source=source_record(),physical_dt=h,substeps=a.substeps,authored_duration_s=e.duration,
        frames_requested=frames,frames_completed=0,physical_seconds=0.,teacher_trajectory_reads=0,optimizer_updates=0,
        nn_backbone_calls=0,checkpoint=str(a.checkpoint) if a.checkpoint else None,
        checkpoint_sha256=hashlib.file_digest(a.checkpoint.open('rb'),'sha256').hexdigest() if a.checkpoint else None,
        self_contact_enabled=a.self_contact,scope='Only prescribed end edges move by command; free interior is solved. No future teacher input during model inference. Self-contact policy is explicit.')
    def write():
        result['wall_seconds']=time.perf_counter()-began
        (a.output/'run.json').write_text(json.dumps(result,indent=2)+'\n')
    write()
    if a.mode=='vbd':
        # All boundary commands are known analytic inputs, not free poses.
        ticks=np.arange(count*a.refinement+1)*h/a.refinement
        theta=np.array([phase(float(t),**e.options)[0] for t in ticks])
        omega=np.gradient(theta,h/a.refinement)
        signs=np.r_[-np.ones(e.ny+1),np.ones(e.ny+1)]
        yy=np.tile(np.linspace(-e.width/2,e.width/2,e.ny+1),2)
        angle=theta[:,None]*signs[None]/2;rate=omega[:,None]*signs[None]/2
        pin_x=np.stack((np.broadcast_to(signs*e.span/2,angle.shape),yy*np.cos(angle),e.height+yy*np.sin(angle)),-1).astype(np.float32)
        pin_v=np.stack((np.zeros_like(angle),-yy*np.sin(angle)*rate,yy*np.cos(angle)*rate),-1).astype(np.float32)
        from wp_vbd.cloth_twist_kernels import impose,record,bump,restore_pin_velocity
        pins=wp.array(e.pins,dtype=wp.int32);px=wp.array(pin_x,dtype=wp.vec3);pv=wp.array(pin_v,dtype=wp.vec3)
        micro_clock=wp.zeros(1,dtype=wp.int32);macro_clock=wp.zeros(1,dtype=wp.int32)
        positions=wp.empty((count+1,e.model.particle_count),dtype=wp.vec3);velocities=wp.empty_like(positions)
        def make():
            collision=newton.CollisionPipeline(e.model,deterministic=True)
            return collision,collision.contacts(),newton.solvers.SolverVBD(e.model,**options)
        collision,contacts,solver=make()
        e.state_0.clear_forces();collision.collide(e.state_0,contacts)
        solver.step(e.state_0,e.state_1,e.control,contacts,h/a.refinement)
        wp.synchronize();del solver,collision,contacts
        for state in (e.state_0,e.state_1):wp.copy(state.particle_q,e.model.particle_q);state.particle_qd.zero_()
        collision,contacts,solver=make()
        wp.launch(record,e.model.particle_count,inputs=[e.state_0.particle_q,e.state_0.particle_qd,macro_clock,positions,velocities])
        wp.load_module(module=sys.modules[impose.__module__],device='cuda:0')
        with wp.ScopedCapture() as capture:
            for macro in range(a.substeps):
                for micro in range(a.refinement):
                    wp.launch(bump,1,inputs=[micro_clock])
                    wp.launch(impose,len(e.pins),inputs=[pins,px,pv,micro_clock,e.state_0.particle_q,e.state_1.particle_q,e.state_0.particle_qd,e.state_1.particle_qd])
                    e.state_0.clear_forces();collision.collide(e.state_0,contacts)
                    solver.step(e.state_0,e.state_1,e.control,contacts,h/a.refinement)
                    e.state_0,e.state_1=e.state_1,e.state_0
                wp.launch(restore_pin_velocity,len(e.pins),inputs=[pins,pv,micro_clock,e.state_0.particle_qd])
                wp.launch(bump,1,inputs=[macro_clock])
                wp.launch(record,e.model.particle_count,inputs=[e.state_0.particle_q,e.state_0.particle_qd,macro_clock,positions,velocities])
        for frame in range(frames):
            wp.capture_launch(capture.graph)
            if (frame+1)%60==0:wp.synchronize();print('VBD frames',frame+1,'/',frames,flush=True)
        wp.synchronize();x=positions.numpy();v=velocities.numpy();times=np.arange(count+1)*h
        result.update(reference_iterations=a.iterations,reference_refinement=a.refinement,native_dynamics_calls=count*a.refinement,
            reference_pose_contract='immutable_fk_matching_model_joint_q',frames_completed=frames)
    else:
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
        from wp_vbd.mixed_solver import MixedSolver
        from wp_vbd.surface_joint_scene import export_model
        from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
        from wp_vbd.inference_policy import configure
        saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        config=configure(saved['model_config'],'assembly')
        if a.self_contact:config['particle_self_contact_v58']=True
        network=MixedSolver(config).to('cuda:0').eval();network.load_state_dict(saved['model'],strict=True)
        for cls,prefix in [(newton.solvers.SolverVBD,'vbd'),(newton.solvers.SolverFeatherstone,'featherstone')]:
            def forbid(*args,_prefix=prefix,**kwargs):forbidden[_prefix+'_step']+=1;raise AssertionError('Native dynamics forbidden in model inference')
            cls.__init__=forbid;cls.step=forbid
        if a.self_contact:
            from wp_vbd.self_contact_scene import export_model as export_self
            from wp_vbd.self_contact_runtime import SelfContactExampleSolver
            scene=export_self(e.model,cfg,'research.cloth_twist',newton,h,'cuda:0',motion_budget=.03,broad_phase='kdtree',max_rows=200000)
        else:scene=export_model(e.model,cfg,'research.cloth_twist',newton,h,'cuda:0')
        scene.metadata.update(detection_motion_budget=.03,bounded_motion_forecast_target_only=True,
            joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',
            independent_object_motion_modes=not a.self_contact,articulation_material_motion_modes=not a.self_contact,
            force_aware_material_anticipation=True,compact_numerical_diagnostics=True)
        runtime=(SelfContactExampleSolver if a.self_contact else SurfaceJointExampleSolver)(network,scene,h,wp,newton,e.model,e.state_0)
        from wp_vbd.live_view import LiveView
        live=LiveView(e.model,enabled=a.window,position=(.7,-.8,.9),target=(0.,0.,.45))
        xx=[wp.to_torch(e.state_0.particle_q).clone()];vv=[wp.to_torch(e.state_0.particle_qd).clone()]
        calls=0
        def count_call(*args):
            nonlocal calls
            calls+=1
        hook=network.protected_response.hierarchy.register_forward_hook(count_call)
        try:
            with torch.no_grad():
                for i in range(count):
                    command(e,(i+1)*h,wp)
                    runtime.step(e.state_0,e.state_1,e.control,None,h)
                    e.state_0,e.state_1=e.state_1,e.state_0
                    xx.append(wp.to_torch(e.state_0.particle_q).clone());vv.append(wp.to_torch(e.state_0.particle_qd).clone())
                    if (i+1)%a.substeps==0:
                        result.update(frames_completed=(i+1)//a.substeps,physical_seconds=(i+1)*h,nn_backbone_calls=calls)
                        if not live.present(e.state_0,(i+1)*h):raise KeyboardInterrupt('Viewer closed')
                        if result['frames_completed']%30==0:write();print(json.dumps({k:result[k] for k in ('frames_completed','physical_seconds','nn_backbone_calls')}),flush=True)
        finally:hook.remove();live.close()
        x=torch.stack(xx).cpu().numpy();v=torch.stack(vv).cpu().numpy();times=np.arange(len(x))*h
        result.update(nn_backbone_calls=calls,forbidden_solver_calls=forbidden,checkpoint_step=saved.get('step'))
    rest=e.material_rest[e.faces].astype(float);edges=rest[:,1:]-rest[:,:1]
    current=x[:,e.faces].astype(float);current=current[:,:,1:]-current[:,:,:1]
    f=np.linalg.solve(np.linalg.cholesky(edges@edges.swapaxes(-1,-2))[None],current)
    metric=f@f.swapaxes(-1,-2);stretch=np.sqrt(np.linalg.eigvalsh(metric).clip(0));area=np.sqrt(np.linalg.det(metric).clip(0))
    audit=dict(finite=bool(np.isfinite(x).all() and np.isfinite(v).all()),maximum_principal_stretch=float(stretch.max()),
        minimum_triangle_area_ratio=float(area.min()),maximum_speed_m_s=float(np.linalg.norm(v,axis=-1).max()))
    audit['valid']=audit['finite'] and audit['maximum_principal_stretch']<1.6 and audit['minimum_triangle_area_ratio']>.25 and audit['maximum_speed_m_s']<5
    np.savez_compressed(a.output/'trajectory.npz',particle_position=x,particle_velocity=v,physical_time=times,
        particle_rest=e.model.particle_q.numpy(),particle_material_rest=e.material_rest,faces=e.faces,pins=e.pins,
        particle_mass=e.model.particle_mass.numpy(),body_pose=np.empty((len(x),0,7),np.float32),body_velocity=np.empty((len(x),0,6),np.float32))
    result.update(status='COMPLETE' if audit['valid'] else 'INVALID_TRAJECTORY',physical_seconds=float(times[-1]),
        physical_substeps=len(x)-1,endpoint_audit=audit);write();print(json.dumps(audit),flush=True)
    if not audit['valid']:raise SystemExit(1)


if __name__=='__main__':main()
