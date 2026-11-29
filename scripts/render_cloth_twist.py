"""Two-view replay of recorded twist geometry, explicitly labeling VBD/NN."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--recording',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    run=json.loads((a.recording/'run.json').read_text())
    if run['status']!='COMPLETE':raise ValueError('Complete validated trajectory required')
    reference=run['mode']=='continuous_pure_vbd_teacher'
    if not reference and (run['mode']!='shared_network_inference' or any(run['forbidden_solver_calls'].values()) or run['teacher_trajectory_reads']):
        raise ValueError('Independent model recording required')
    os.environ.update(CUDA_VISIBLE_DEVICES='',PYGLET_HEADLESS='1',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',
        MESA_LOADER_DRIVER_OVERRIDE='llvmpipe',__GLX_VENDOR_LIBRARY_NAME='mesa',LP_NUM_THREADS='2')
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from PIL import Image,ImageDraw,ImageFont
    import imageio_ffmpeg
    from wp_vbd.cloth_twist_scene import build,phase
    from wp_vbd.cloth_appearance import vertex_normals,fabric_texture
    torch.set_num_threads(1);wp.init();wp.set_device('cpu')
    def forbid(*args,**kwargs):raise AssertionError('No dynamics in replay renderer')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=forbid;cls.step=forbid
    e=build(wp,newton,device='cpu',**run['parameters'])
    with np.load(a.recording/'trajectory.npz') as tape:
        points=tape['particle_position'];times=tape['physical_time'];faces=tape['faces']
    stride=round(1/(60*np.median(np.diff(times))))
    if stride<1 or not np.allclose(np.diff(times)*stride,1/60,atol=1e-8):raise ValueError('60Hz selection requires actual saved frames')
    viewer=newton.viewer.ViewerGL(width=944,height=748,vsync=False,headless=True,enable_cuda_interop=newton.viewer.ViewerGL.CudaInterop.NONE)
    viewer.set_model(e.model);viewer.show_ui=False;viewer.show_particles=False;viewer.show_triangles=False
    viewer.renderer.draw_sky=False;viewer.renderer.draw_fps=False;viewer.renderer.draw_edges=False
    viewer.renderer.background_color=(.9,.93,.97);viewer.renderer.sky_upper=(.9,.93,.97);viewer.renderer.spotlight_enabled=False
    mesh=wp.empty(len(e.material_rest),dtype=wp.vec3,device='cpu');normals=wp.empty_like(mesh)
    indices=wp.array(faces.ravel(),dtype=wp.int32,device='cpu')
    uv=wp.array(np.array([(i/e.nx,j/e.ny) for i in range(e.nx+1) for j in range(e.ny+1)],np.float32),dtype=wp.vec2,device='cpu')
    pins=wp.empty(len(e.pins),dtype=wp.vec3,device='cpu');texture=fabric_texture()
    pin_colors=wp.array(np.tile(np.array([.94,.60,.12],np.float32),(len(e.pins),1)),dtype=wp.vec3,device='cpu')
    cameras=[((.65,-.65,.90),(0.,0.,.46),'Twist / untwist / free relaxation'),
             ((.08,-.62,.63),(0.,0.,.46),'Free cloth folds / prescribed end edges')]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',26)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
    def frame(i):
        mesh.assign(points[i]);normals.assign(vertex_normals(points[i],faces));pins.assign(points[i,e.pins])
        e.state_0.particle_q.assign(points[i])
        canvas=Image.new('RGB',(1920,900),(18,28,45));draw=ImageDraw.Draw(canvas)
        title=f'PURE VBD reference | {run["reference_iterations"]} iterations x {run["reference_refinement"]} microsteps | no network' if reference else f'SHARED MODEL | checkpoint s{run["checkpoint_step"]} | 3 nominal substeps | A1 + N1'
        draw.text((20,15),title,font=font,fill='white')
        for j,(position,target,label) in enumerate(cameras):
            viewer.set_camera(wp.vec3(*position));viewer.camera.look_at(np.asarray(target))
            viewer.begin_frame(float(times[i]))
            viewer.log_state(e.state_0)
            viewer._log_mesh('/fabric',mesh,indices,normals=normals,uvs=uv,texture=texture,color=(1.,1.,1.),roughness=.95,metallic=0.,reuse_texture=True,backface_culling=False)
            viewer.log_points('/prescribed_edges',pins,radii=.003,colors=pin_colors)
            viewer.end_frame();canvas.paste(Image.fromarray(viewer.get_frame(render_ui=False).numpy()[...,:3]),(8+j*960,95))
            draw.text((18+j*960,60),label,font=small,fill=(190,213,240))
        angle,label=phase(float(times[i]),**e.options)
        draw.text((20,851),f'Physical time {times[i]:.3f}s | {label} | relative twist {np.rad2deg(angle):.1f} deg | bend {e.parameters["bending"]:g}',font=small,fill=(225,220,200))
        draw.text((20,878),'Only end edges are prescribed | free interior dynamics | 0.5x offline replay | no geometry filtering',font=small,fill=(170,220,235))
        return np.asarray(canvas)
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True);writer=None;count=0;thumbnails=[]
    chosen={int(np.argmin(abs(times-t))) for t in np.linspace(0,times[-1],6)}
    try:
        first=frame(0);Image.fromarray(first).save(a.output.with_suffix('.poster.png'))
        writer=imageio_ffmpeg.write_frames(str(a.output),(1920,900),fps=30,codec='libx264',quality=8,macro_block_size=2,
            output_params=['-movflags','+faststart','-preset','fast','-threads','2']);writer.send(None)
        for _ in range(15):writer.send(first);count+=1
        for i in range(0,len(times),stride):
            last=frame(i);writer.send(last);count+=1
            if any(abs(i-c)<=stride//2 for c in chosen):thumbnails.append(Image.fromarray(last).resize((640,300)))
        for _ in range(30):writer.send(last);count+=1
        Image.fromarray(last).save(a.output.with_suffix('.final.png'))
        sheet=Image.new('RGB',(1920,600),(18,28,45))
        for k,im in enumerate(thumbnails[:6]):sheet.paste(im,((k%3)*640,(k//3)*300))
        sheet.save(a.output.with_suffix('.contact_sheet.png'))
    finally:
        if writer:writer.close()
        viewer.close()
    a.output.with_suffix('.json').write_text(json.dumps(dict(recording=str(a.recording.resolve()),physical_seconds=float(times[-1]),
        video_frames=count,fps=30,playback_speed=.5,initial_hold_frames=15,final_hold_frames=30,pure_vbd_reference=reference,
        geometry_filtering=False,temporal_interpolation=False,native_dynamics_calls_during_render=0),indent=2)+'\n')


if __name__=='__main__':main()
