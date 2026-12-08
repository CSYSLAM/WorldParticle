"""Render the free cloth corner lift with overview and close-up cameras."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--snapshot-only',action='store_true')
    p.add_argument('--cloth-style',choices=('fabric','diagnostic'),default='fabric')
    p.add_argument('--reference',action='store_true',help='Explicitly render a pure VBD reference, labeled as such')
    a=p.parse_args()
    run=json.loads((a.recording/'run.json').read_text())
    preview=run['mode']=='asset_geometry_preview'
    continuation=run['mode']=='continuous_pure_vbd_continuation'
    reference=run['mode'] in ('continuous_pure_vbd_teacher','continuous_pure_vbd_continuation')
    if reference!=a.reference:p.error('Pure VBD references require --reference; never label a model recording as a reference')
    if not preview and not reference and run['mode']!='shared_network_inference':
        raise ValueError('This renderer labels shared-model inference only')
    if preview and not a.snapshot_only:
        p.error('Geometry previews are snapshots only')
    if any(run.get('forbidden_solver_calls',{}).values()) or run.get('teacher_trajectory_reads',0):
        raise ValueError('Only independent model trajectories may be rendered')
    os.environ.update(CUDA_VISIBLE_DEVICES='',LIBGL_ALWAYS_SOFTWARE='1',MESA_LOADER_DRIVER_OVERRIDE='llvmpipe',
        __GLX_VENDOR_LIBRARY_NAME='mesa',LP_NUM_THREADS='2')
    os.environ.setdefault('PYGLET_HEADLESS','1')
    os.environ.setdefault('EGL_PLATFORM','surfaceless')
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    if newton_revision()!=run['newton_source']['revision']:
        raise ValueError('Use the recorded Newton revision')
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from PIL import Image,ImageDraw,ImageFont
    import imageio_ffmpeg
    from wp_vbd.franka_cloth_corner_scene import build,command,recorded_build_options
    from wp_vbd.cloth_appearance import vertex_normals,fabric_texture
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    def forbidden(*args,**kwargs):
        raise AssertionError('No dynamics during video rendering')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbidden
        cls.step=forbidden
    style=run.get('grasp_style','side')
    e=build(wp,newton,device='cpu',initialize_controls=False,**recorded_build_options(run))
    # Display-only checks reveal bending; recorded geometry is unchanged.
    n=e.resolution;block=max(1,n//4)
    colors=[(.12,.48,.76) if ((i//2)%n//block+(i//2)//n//block)%2 else (.36,.74,.91)
            for i in range(e.model.tri_count)]
    if a.cloth_style=='diagnostic':e.model.tri_color.assign(np.asarray(colors,dtype=np.float32))
    with np.load(a.recording/'trajectory.npz') as tape:
        particles=tape['particle_position'];bodies=tape['body_pose'];times=tape['physical_time']
        assert np.array_equal(tape['faces'],e.model.tri_indices.numpy())
    feedback_phases = None
    if reference and not continuation and run.get('hold_start_s') is not None:
        feedback = json.loads((a.recording / 'feedback.json').read_text())
        if len(feedback) != len(times):
            raise ValueError('Feedback phases must align with the saved trajectory')
        feedback_phases = [row['phase'].replace('_', ' ') for row in feedback]
    stride=max(1,round(1/(60*float(np.median(np.diff(times)))))) if reference else 1
    if stride>1:
        particles=particles[::stride];bodies=bodies[::stride];times=times[::stride]
        if feedback_phases is not None:
            feedback_phases = feedback_phases[::stride]
    viewer=newton.viewer.ViewerGL(width=944,height=748,vsync=False,headless=True,
        enable_cuda_interop=newton.viewer.ViewerGL.CudaInterop.NONE)
    viewer.set_model(e.model)
    if a.cloth_style=='fabric':viewer.show_triangles=False
    viewer.show_ui=False;viewer.show_particles=False;viewer.show_joints=False;viewer.show_contacts=False
    viewer.renderer.draw_sky=False;viewer.renderer.draw_fps=False;viewer.renderer.draw_edges=False
    viewer.renderer.background_color=(.90,.93,.97);viewer.renderer.spotlight_enabled=False
    mesh_faces=e.model.tri_indices.numpy().astype(np.int32)
    mesh_indices=wp.array(mesh_faces.ravel(),dtype=wp.int32,device='cpu')
    mesh_points=wp.empty(e.model.particle_count,dtype=wp.vec3,device='cpu')
    mesh_normals=wp.empty_like(mesh_points)
    uv=np.array([(i/n,j/n) for i in range(n+1) for j in range(n+1)],dtype=np.float32)
    mesh_uv=wp.array(uv,dtype=wp.vec2,device='cpu');texture=fabric_texture()
    cameras=[((.82,.12,.96),(-.20,-.43,.31),'Franka / one-corner cloth lift'),
        ((.45,-.20,.67),(-.05,-.53,.34),'Frictional pinch / free cloth drape')]
    if style=='overhead':
        cameras[1]=((.28,-.95,.58),(-.07,-.57,.32),'Top-down grasp / free cloth drape')
    elif feedback_phases is not None:
        cameras[1]=((.26,-.93,.56),(-.100,-.478,.325),'Fingertip contact / cloth drape')
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',26)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
    def frame(index):
        e.state_0.particle_q.assign(particles[index]);e.state_0.body_q.assign(bodies[index])
        if a.cloth_style=='fabric':
            mesh_points.assign(particles[index]);mesh_normals.assign(vertex_normals(particles[index],mesh_faces))
        canvas=Image.new('RGB',(1920,900),(18,28,45));draw=ImageDraw.Draw(canvas)
        if preview:
            title='Franka cloth / GEOMETRY PREVIEW ONLY'
        elif reference:
            label='PURE VBD CONTINUATION' if continuation else 'PURE VBD REFERENCE'
            if feedback_phases is not None and run.get('mimic_disabled'):
                label = 'PURE VBD EXPERIMENT'
            title=f'Franka cloth | {label} | {run["reference_iterations"]} iterations x {run["reference_refinement"]} microsteps | no network'
        else:
            title=f'Franka cloth | shared model s{run["checkpoint_step"]} | {run["device"]} | A{run["analytic_predictor_rounds"]}+N{run["model_unroll"]}'
        material=run.get('material_correction',{})
        architecture = run.get('model_architecture', '')
        if not preview and not reference and architecture.startswith('shared_residual_optimizer_'):
            title += ' | shared residual updates'
        elif not preview and not reference and architecture.startswith('shared_direct_response_'):
            title+=' | analytic seed + learned correction'
        elif not preview and not reference and material:
            mode='omitted' if material.get('omitted_final_stage_calls',0) else 'learned' if material.get('enabled') else 'analytic'
            title+=f' | final material: {mode}'
        draw.text((20,15),title,font=font,fill='white')
        for j,(position,target,label) in enumerate(cameras):
            viewer.set_camera(wp.vec3(*position));viewer.camera.look_at(np.array(target))
            viewer.begin_frame(float(times[index]));viewer.log_state(e.state_0)
            if a.cloth_style=='fabric':
                # The pinned viewer enables the texture material channel
                # and caches its upload on this model-visual path.
                viewer._log_mesh('/fabric_surface',mesh_points,mesh_indices,normals=mesh_normals,
                    uvs=mesh_uv,texture=texture,backface_culling=False,roughness=.95,metallic=0.,
                    color=(1.,1.,1.),reuse_texture=True)
            viewer.end_frame()
            canvas.paste(Image.fromarray(viewer.get_frame(render_ui=False).numpy()[...,:3]),(8+j*960,95))
            draw.text((18+j*960,60),label,font=small,fill=(190,213,240))
        source_time=float(times[index])+run.get('source_start_time_s',0.)
        clock=f'Physical time {times[index]:.3f} s'
        if continuation:clock+=f' | source time {source_time:.3f} s'
        phase = command(source_time, style)[2] if feedback_phases is None else feedback_phases[index]
        draw.text((20,851),f'{clock} | {phase} | {style} pinch / free cloth',font=small,fill=(225,220,200))
        footer='No cloth pins or gripper attachment | 0.5x offline replay; not realtime' if not preview else 'Kinematic clearance check; no physics inference in this preview'
        if reference:footer='Continuous pure VBD dynamics | reference comparison only | 0.5x offline replay'
        if feedback_phases is not None and run.get('mimic_disabled'):
            footer = 'Pure VBD | independent finger motors, synchronized targets | 0.5x offline replay'
            physical = run['physical_parameters']
            if physical.get('flat_finger_pad', 0.) > 0.:
                footer += f' | {1000 * physical.get("flat_pad_span", .022):.0f} mm fitted fingertip pads'
        if continuation:footer='Native continuation from recorded model state | immutable original rest reference | no network updates'
        if not preview and not reference and run['status']!='COMPLETE':
            footer=('No accepted simulation frame | initial pose only' if len(times)==1
                    else f'Partial recording | inference ended at {times[-1]:.3f} s')
        draw.text((20,878),footer,font=small,fill=(170,220,235))
        return np.asarray(canvas)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    writer=None;count=0;thumbnails=[]
    # Include the real final hold, which can extend beyond the2.8s motor plan.
    sheet_times=(0.,.25,.9,1.5,2.1,float(times[-1])) if style=='side' else (0.,.2,.8,1.4,2.0,float(times[-1]))
    if feedback_phases is not None:
        close = float(times[feedback_phases.index('close')])
        short_lift = float(times[feedback_phases.index('short lift')])
        lift = float(times[feedback_phases.index('lift')])
        hold = float(run['hold_start_s'])
        sheet_times = (0., close, short_lift, (lift + hold) / 2, hold, float(times[-1]))
    selected=set(np.argmin(abs(times-t)) for t in sheet_times)
    try:
        first=frame(0);Image.fromarray(first).save(a.output.with_suffix('.poster.png'))
        if a.snapshot_only:
            last=frame(len(times)-1)
        else:
            if a.output.exists():raise FileExistsError(a.output)
            writer=imageio_ffmpeg.write_frames(str(a.output),(1920,900),fps=30,codec='libx264',quality=8,
                macro_block_size=2,output_params=['-movflags','+faststart','-preset','fast','-threads','2'])
            writer.send(None)
            for _ in range(15):writer.send(first);count+=1
            for i in range(len(times)):
                last=frame(i)
                if i in selected:thumbnails.append(Image.fromarray(last).resize((640,300)))
                dt=times[min(i+1,len(times)-1)]-times[i] if i<len(times)-1 else 1/60
                for _ in range(max(1,round(dt*60))):writer.send(last);count+=1
            for _ in range(30):writer.send(last);count+=1
        Image.fromarray(last).save(a.output.with_suffix('.final.png'))
        if thumbnails:
            sheet=Image.new('RGB',(1920,600),(18,28,45))
            for i,panel in enumerate(thumbnails):sheet.paste(panel,((i%3)*640,(i//3)*300))
            sheet.save(a.output.with_suffix('.contact_sheet.png'))
    finally:
        if writer:writer.close()
        viewer.close()
    a.output.with_suffix('.json').write_text(json.dumps(dict(recording=str(a.recording.resolve()),
        physical_seconds=float(times[-1]),video_frames=count,fps=30,playback_speed=.5,cameras=cameras,
        initial_hold_frames=15,final_hold_frames=30,
        contact_sheet_saved_times=[float(times[i]) for i in sorted(selected)],
        geometry_only=preview,full_dynamics_calls_during_render=0,cloth_style=a.cloth_style,
        pure_vbd_reference=reference,native_continuation=continuation,
        source_start_time_s=run.get('source_start_time_s',0.),recorded_frame_stride=stride,
        recorded_vertices_unchanged=True,geometry_subdivision=False,temporal_smoothing=False),indent=2)+'\n')


if __name__=='__main__':
    main()
