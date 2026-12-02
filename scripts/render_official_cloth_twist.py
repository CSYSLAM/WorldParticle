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
    parser.add_argument('--contact-sheet-only',action='store_true',help='Render six saved states to a PNG for fast visual review')
    parser.add_argument('--comparison-view',choices=('front','oblique','closeup'),default='front')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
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
    if args.recording:
        record=json.loads((args.recording/'recording.json').read_text())
        unqualified=record['status']!='MODEL_RECORDING_COMPLETE'
        partial=record['frames']<record['requested_frames']
        if unqualified and not args.allow_partial:raise ValueError('Incomplete or failed model states require explicit --allow-partial')
        if record.get('preview_asset') is not None or record['teacher_trajectory_reads'] or any(record['full_vbd_prediction_calls'].values()):raise ValueError('Original-asset independent model recording required')
        with np.load(args.recording/'static.npz') as tape:
            if not np.array_equal(tape['rest'],rest) or not np.array_equal(tape['faces'],faces):raise ValueError('Model asset differs from reference')
        model=np.load(args.recording/'particle_position.npy',mmap_mode='r')[:record['frames']+1]
        times=np.arange(len(model))*record['frame_dt']
        indices=np.rint(times/meta['dt']).astype(int)
        if indices[-1]>=len(reference):raise ValueError('Reference does not cover model timeline')
        reference=reference[indices]
    else:
        stride=round(1/(60*meta['dt']))
        if abs(stride*meta['dt']-1/60)>1e-9:raise ValueError('Native grid must have exact display endpoints')
        times=np.arange(0,len(reference),stride)*meta['dt'];reference=reference[::stride];model=None
    viewer=newton.viewer.ViewerGL(width=944,height=748,vsync=False,headless=True,
        enable_cuda_interop=newton.viewer.ViewerGL.CudaInterop.NONE)
    viewer.set_model(example.model);viewer.show_ui=False;viewer.show_triangles=False;viewer.show_particles=False
    viewer.renderer.draw_sky=False;viewer.renderer.draw_fps=False;viewer.renderer.draw_edges=False
    viewer.renderer.background_color=(.90,.93,.97)
    viewer.renderer.sky_upper=viewer.renderer.background_color
    if hasattr(viewer.renderer,'draw_grid'):viewer.renderer.draw_grid=False
    viewer.renderer.spotlight_enabled=False
    mesh=wp.empty(2500,dtype=wp.vec3,device='cpu');normal=wp.empty_like(mesh)
    triangles=wp.array(faces.ravel(),dtype=wp.int32,device='cpu')
    uv=wp.array(np.array([(i/49,j/49) for i in range(50) for j in range(50)],dtype=np.float32),dtype=wp.vec2,device='cpu')
    texture=fabric_texture();font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',25)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    def frame(index):
        canvas=Image.new('RGB',(1920,900),(18,28,45));draw=ImageDraw.Draw(canvas)
        draw.text((18,14),'OFFICIAL Newton cloth_twist | original 2500-particle asset | ZERO gravity',font=font,fill='white')
        comparison_camera={'front':(2.25,0.,0.),'oblique':(2.0,1.7,.9),'closeup':(.55,0.,0.)}[args.comparison_view]
        panes=[(reference[index],comparison_camera if model is not None else (2.25,0.,0.),'Original VBD reference: 10 substeps / 4 iterations')]
        if model is None:panes.append((reference[index],(2.0,1.7,.9),'Original VBD reference: oblique view'))
        else:
            nominal=record['physical_substeps_per_frame']
            steps=f'{nominal} nominal substeps' if nominal is not None else 'adaptive 2–3 substeps'
            panes.append((model[index],comparison_camera,f'Independent model: {steps}'+
                          (' | INCOMPLETE' if partial else ' | CHECKS FAILED' if unqualified else '')))
        for column,(points,camera,label) in enumerate(panes):
            mesh.assign(points);normal.assign(vertex_normals(points,faces))
            viewer.set_camera(wp.vec3(*camera));viewer.camera.look_at(np.zeros(3))
            viewer.begin_frame(float(times[index]))
            viewer._log_mesh('/official_cloth',mesh,triangles,normals=normal,uvs=uv,texture=texture,
                color=(1.,1.,1.),roughness=.95,metallic=0.,reuse_texture=True,backface_culling=False)
            viewer.end_frame()
            canvas.paste(Image.fromarray(viewer.get_frame(render_ui=False).numpy()[...,:3]),(8+960*column,95))
            draw.text((18+960*column,60),label,font=small,fill=(185,215,240))
        draw.text((18,850),f'Physical time {times[index]:.3f}s | original opposite-end rotation: 60 deg/s per end, stop at 10s',font=small,fill=(230,220,200))
        draw.text((18,878),'Exact saved geometry | 0.5x offline playback | no geometry filtering or frame interpolation'+(' | NOT a complete-task pass' if unqualified else ''),font=small,fill=(170,220,235))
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
                original_particles=2500,partial_model=partial,model_status=record['status'] if record else None,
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
        original_particles=2500,partial_model=partial,model_status=record['status'] if record else None,physical_seconds=float(times[-1]),video_frames=count,
        comparison_view=args.comparison_view if model is not None else None,
        playback_speed=.5,geometry_filtering=False,temporal_interpolation=False,native_dynamics_during_render=0),indent=2)+'\n')


if __name__=='__main__':main()
