"""Render original official geometry, optionally comparing independent model states."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--recording',type=Path)
    parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--conforming-coarse-recording',action='store_true',
                        help='Compare a declared conforming coarse replay against the original reference')
    parser.add_argument('--contact-sheet-only',action='store_true',help='Render six saved states to a PNG for fast visual review')
    parser.add_argument('--comparison-view',choices=('front','oblique','closeup'),default='front')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.conforming_coarse_recording and args.recording is None:
        parser.error('--conforming-coarse-recording requires --recording')
    if args.contact_sheet_only and args.output.suffix.lower()!='.png':
        raise ValueError('--contact-sheet-only requires a PNG output path')
    if args.output.exists():raise FileExistsError(args.output)
    os.environ.update(CUDA_VISIBLE_DEVICES='',PYGLET_HEADLESS='1',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',
        MESA_LOADER_DRIVER_OVERRIDE='llvmpipe',__GLX_VENDOR_LIBRARY_NAME='mesa',LP_NUM_THREADS='2')
    import numpy as np
    import torch
    import warp as wp
    from PIL import Image,ImageDraw,ImageFont
    import imageio_ffmpeg
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.cloth_appearance import vertex_normals,fabric_texture
    torch.set_num_threads(1);wp.init();wp.set_device('cpu')
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    example,_,_=make_example('cloth.example_cloth_twist',reference=False,preserve_defaults=True,
        viewer=newton.viewer.ViewerNull(num_frames=1))
    def forbidden(*args,**kwargs):raise AssertionError('No dynamics while rendering saved states')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbidden;cls.step=forbidden
    rest=example.model.particle_q.numpy();faces=example.faces
    if len(rest)!=2500:raise ValueError('Original 2500-particle asset required')
    with np.load(args.reference) as tape:
        meta=json.loads(str(tape['metadata']))
        if meta['official_demo']!='cloth.example_cloth_twist' or meta['reference_final_check']!='PASS':raise ValueError('Qualified official reference required')
        if not np.array_equal(tape['rest_x'][:2500],rest):raise ValueError('Reference asset differs from original')
        if not np.array_equal(tape['triangles'],faces):raise ValueError('Reference topology differs')
        reference=tape['x'][:,:2500].astype(np.float32)
    partial=False;unqualified=False;record=None
    model_faces = faces
    model_count = len(rest)
    authored_duration = 11.
    if args.recording:
        record=json.loads((args.recording/'recording.json').read_text())
        unqualified=record['status']!='MODEL_RECORDING_COMPLETE'
        duration = record['frames'] * record['frame_dt']
        partial=record['frames']<record['requested_frames'] or duration<authored_duration-1e-9
        if (partial or unqualified) and not args.allow_partial:
            raise ValueError('Short or failed recordings require explicit --allow-partial')
        if record['teacher_trajectory_reads'] or any(record['full_vbd_prediction_calls'].values()):
            raise ValueError('Use independent model dynamics')
        if args.conforming_coarse_recording:
            from wp_vbd.cloth_twist_preview import checkerboard_triangles

            display = record.get('original_display_surface') or {}
            resolution = 2 * (record.get('preview_asset') or {}).get('resolution', 0) - 1
            if (display.get('surface_kind') != 'conforming_coarse_subdivision' or resolution < 3
                    or display.get('states_geometry_checked') != record['frames'] + 1):
                raise ValueError('Use a recorded and checked conforming display mesh')
            model_count = resolution**2
            with np.load(args.recording / 'refined_static.npz') as tape:
                model_faces = tape['faces']
                if tape['rest'].shape != (model_count, 3) or not np.array_equal(
                        model_faces, checkerboard_triangles(resolution)):
                    raise ValueError('Conforming display topology differs from its recorded declaration')
            pose_path = args.recording / 'refined_particle_position.npy'
        else:
            if record.get('preview_asset') is not None:
                raise ValueError('Original-asset independent model recording required')
            with np.load(args.recording/'static.npz') as tape:
                if not np.array_equal(tape['rest'],rest) or not np.array_equal(tape['faces'],faces):
                    raise ValueError('Model asset differs from reference')
            pose_path = args.recording / 'particle_position.npy'
        model=np.load(pose_path,mmap_mode='r')[:record['frames']+1]
        if model.shape != (record['frames'] + 1, model_count, 3):
            raise ValueError('Model recording is missing its declared frames')
        times=np.arange(len(model))*record['frame_dt']
        indices=np.rint(times/meta['dt']).astype(int)
        if indices[-1]>=len(reference):raise ValueError('Reference does not cover model timeline')
        reference=reference[indices]
    else:
        stride=round(1/(60*meta['dt']))
        if abs(stride*meta['dt']-1/60)>1e-9:raise ValueError('Native grid must have exact display endpoints')
        times=np.arange(0,len(reference),stride)*meta['dt'];reference=reference[::stride];model=None
    native_step = f"{1. / meta['dt']:.0f} Hz"
    iterations = meta.get('actual_vbd_iterations', meta.get('teacher_iterations'))
    native_label = f'VBD reference | {native_step}' + (f' | {iterations} iterations' if iterations is not None else '')
    viewer=newton.viewer.ViewerGL(width=944,height=748,vsync=False,headless=True,
        enable_cuda_interop=newton.viewer.ViewerGL.CudaInterop.NONE)
    viewer.set_model(example.model);viewer.show_ui=False;viewer.show_triangles=False;viewer.show_particles=False
    viewer.renderer.draw_sky=False;viewer.renderer.draw_fps=False;viewer.renderer.draw_edges=False
    viewer.renderer.background_color=(.90,.93,.97)
    viewer.renderer.sky_upper=viewer.renderer.background_color
    if hasattr(viewer.renderer,'draw_grid'):viewer.renderer.draw_grid=False
    viewer.renderer.spotlight_enabled=False
    def mesh_buffers(triangles, count):
        mesh = wp.empty(count, dtype=wp.vec3, device='cpu')
        indices = wp.array(triangles.ravel(), dtype=wp.int32, device='cpu')
        coordinate = np.linspace(0., 1., round(count**.5), dtype=np.float32)
        uv = np.stack(np.meshgrid(coordinate, coordinate, indexing='ij'), axis=-1).reshape(-1, 2)
        return mesh, wp.empty_like(mesh), indices, wp.array(uv, dtype=wp.vec2, device='cpu')

    reference_buffers = mesh_buffers(faces, len(rest))
    model_buffers = (mesh_buffers(model_faces, model_count) if args.conforming_coarse_recording else reference_buffers)
    texture=fabric_texture();font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',25)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    def frame(index):
        canvas=Image.new('RGB',(1920,900),(18,28,45));draw=ImageDraw.Draw(canvas)
        title = 'Newton cloth_twist | native original and conforming coarse replay' if args.conforming_coarse_recording else (
            'OFFICIAL Newton cloth_twist | original 2500-particle asset | ZERO gravity')
        draw.text((18,14),title,font=font,fill='white')
        comparison_camera={'front':(2.25,0.,0.),'oblique':(2.0,1.7,.9),'closeup':(.55,0.,0.)}[args.comparison_view]
        panes=[(reference[index],comparison_camera if model is not None else (2.25,0.,0.),native_label,
                faces, reference_buffers)]
        if model is None:panes.append((reference[index],(2.0,1.7,.9),'VBD reference | oblique view',faces,reference_buffers))
        else:
            nominal=record['physical_substeps_per_frame']
            steps=f'{nominal} nominal substeps' if nominal is not None else 'adaptive substeps'
            asset = f" | {record['preview_asset']['particles']} physics vertices" if args.conforming_coarse_recording else ''
            panes.append((model[index],comparison_camera,f'Independent model: {steps}'+asset+
                          (' | PREFIX' if partial else ' | CHECKS FAILED' if unqualified else ''),
                          model_faces,model_buffers))
        for column,(points,camera,label,topology,buffers) in enumerate(panes):
            mesh,normal,triangles,uv = buffers
            mesh.assign(points);normal.assign(vertex_normals(points,topology))
            viewer.set_camera(wp.vec3(*camera));viewer.camera.look_at(np.zeros(3))
            viewer.begin_frame(float(times[index]))
            viewer._log_mesh('/official_cloth',mesh,triangles,normals=normal,uvs=uv,texture=texture,
                color=(1.,1.,1.),roughness=.95,metallic=0.,reuse_texture=True,backface_culling=False)
            viewer.end_frame()
            canvas.paste(Image.fromarray(viewer.get_frame(render_ui=False).numpy()[...,:3]),(8+960*column,95))
            draw.text((18+960*column,60),label,font=small,fill=(185,215,240))
        draw.text((18,850),f'Physical time {times[index]:.3f}s | original opposite-end rotation: 60 deg/s per end, stop at 10s',font=small,fill=(230,220,200))
        footer = 'Saved geometry | 0.5x offline playback'
        if partial:
            footer += f' | {times[-1]:.2f} of {authored_duration:.2f} s'
        draw.text((18,878),footer,font=small,fill=(170,220,235))
        return np.asarray(canvas)
    args.output.parent.mkdir(parents=True,exist_ok=True);writer=None;count=0;thumbnails=[]
    selected=set(np.linspace(0,len(times)-1,6,dtype=int).tolist())
    if args.contact_sheet_only:
        try:
            sheet=Image.new('RGB',(1920,600),(18,28,45))
            for i,index in enumerate(sorted(selected)):
                sheet.paste(Image.fromarray(frame(index)).resize((640,300)),((i%3)*640,(i//3)*300))
            sheet.save(args.output)
            args.output.with_suffix('.json').write_text(json.dumps(dict(
                reference=str(args.reference),recording=str(args.recording) if args.recording else None,
                original_particles=2500,model_display_particles=model_count if model is not None else None,
                conforming_coarse_recording=args.conforming_coarse_recording,partial_model=partial,
                model_status=record['status'] if record else None,
                comparison_view=args.comparison_view if model is not None else None,
                physical_seconds=float(times[-1]),sample_times_seconds=times[sorted(selected)].tolist(),
                geometry_filtering=False,temporal_interpolation=False,native_dynamics_during_render=0),indent=2)+'\n')
        finally:
            viewer.close()
        return
    try:
        first=frame(0);Image.fromarray(first).save(args.output.with_suffix('.poster.png'))
        writer=imageio_ffmpeg.write_frames(str(args.output),(1920,900),fps=30,codec='libx264',quality=8,
            macro_block_size=2,output_params=['-movflags','+faststart','-preset','fast','-threads','2']);writer.send(None)
        for _ in range(15):writer.send(first);count+=1
        for index in range(len(times)):
            last=frame(index);writer.send(last);count+=1
            if index in selected:thumbnails.append(Image.fromarray(last).resize((640,300)))
        for _ in range(30):writer.send(last);count+=1
        Image.fromarray(last).save(args.output.with_suffix('.final.png'))
        sheet=Image.new('RGB',(1920,600),(18,28,45))
        for i,thumb in enumerate(thumbnails[:6]):sheet.paste(thumb,((i%3)*640,(i//3)*300))
        sheet.save(args.output.with_suffix('.contact_sheet.png'))
    finally:
        if writer:writer.close()
        viewer.close()
    args.output.with_suffix('.json').write_text(json.dumps(dict(reference=str(args.reference),recording=str(args.recording) if args.recording else None,
        original_particles=2500,model_display_particles=model_count if model is not None else None,
        conforming_coarse_recording=args.conforming_coarse_recording,
        partial_model=partial,model_status=record['status'] if record else None,physical_seconds=float(times[-1]),video_frames=count,
        comparison_view=args.comparison_view if model is not None else None,
        playback_speed=.5,geometry_filtering=False,temporal_interpolation=False,native_dynamics_during_render=0),indent=2)+'\n')


if __name__=='__main__':main()
