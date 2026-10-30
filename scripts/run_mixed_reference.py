"""Offline VBD reference for the requested mixed demo; never model inference."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',type=Path,default=ROOT/'assets/live/mixed_ground.json')
    parser.add_argument('--iterations',type=int,default=64)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/mixed_v2/reference64')
    parser.add_argument('--window',action='store_true')
    parser.add_argument('--screenshot',type=Path)
    parser.add_argument('--friction',type=float,help='Set ground, particle and body coefficients together')
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/live_v2.json').read_text())
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=config['newton_root'],text=True).strip()
    if sha != config['newton_sha']:
        raise RuntimeError('Reference source pin differs')
    sys.path.insert(0,config['newton_root'])
    import numpy as np
    import warp as wp
    import newton
    from wp_vbd.assets import load_asset_spec
    from wp_vbd.mixed_demo import build_mixed
    from wp_vbd.adapters import np_rotate

    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.config.deterministic=wp.DeterministicMode.NOT_GUARANTEED
    wp.init();wp.set_device('cuda:0')
    asset_sha=hashlib.sha256(args.asset.read_bytes()).hexdigest()
    spec=load_asset_spec(args.asset)
    if args.friction is not None:
        if not np.isfinite(args.friction) or args.friction < 0:raise ValueError('Invalid friction')
        spec['plane'].update(particle_mu=args.friction,ground_mu=args.friction)
        for part in spec['objects']:part['friction']=args.friction
    model,groups=build_mixed(spec,'cuda:0',newton,wp)
    pipeline=newton.CollisionPipeline(model,deterministic=True,soft_contact_gap=.03)
    solver=newton.solvers.SolverVBD(model,iterations=args.iterations,collision_pipeline=pipeline,particle_enable_self_contact=False,rigid_soft_enable_dat=False,deterministic=wp.DeterministicMode.RUN_TO_RUN,friction_epsilon=spec['plane']['friction_epsilon'],rigid_joint_linear_ke=2e4,rigid_joint_angular_ke=2e3)
    a,b=model.state(),model.state(); control=model.control()
    fields=('particle_q','particle_qd','body_q','body_qd')
    snapshot=lambda:{key:getattr(a,key).numpy().copy() for key in fields}
    states=[snapshot()]
    def advance():
        a.clear_forces()
        for key in ('joint_lambda_lin','joint_lambda_ang','joint_drive_lambda','joint_limit_lambda'):
            value=getattr(solver,key,None)
            if value is not None:value.zero_()
        solver.step(a,b,control,None,spec['dt'])
        for key in fields:wp.copy(getattr(a,key),getattr(b,key))
    with wp.ScopedCapture(device='cuda:0') as capture:advance()
    viewer=None
    if args.window:
        viewer=newton.viewer.ViewerGL(width=1920,height=1080,vsync=False)
        viewer.gui.ui.io.set_ini_filename(str(ROOT/'.local/mixed-viewer.ini'))
        viewer.renderer.set_title('VBD REFERENCE ONLY | five-family mixed ground demo')
        viewer.set_model(model)
        viewer.set_camera(wp.vec3(2.5,-3,2))
        viewer.camera.look_at((0,.1,.15))
        def ui(imgui):
            imgui.text('VBD REFERENCE ONLY - no learned stepping')
            imgui.text('Joint / free rigid / softbody / cloth / cable')
            imgui.text(f'Iterations: {args.iterations}')
        viewer.register_ui_callback(ui,position='panel')
    start=time.perf_counter()
    while len(states) <= spec['steps'] and (viewer is None or viewer.is_running()):
        if viewer is None or viewer.should_step():
            wp.capture_launch(capture.graph)
            values=snapshot()
            if not all(np.isfinite(v).all() for v in values.values()):
                raise RuntimeError('Nonfinite reference state')
            states.append(values)
            if (len(states)-1)%60 == 0:print(f'Reference step {len(states)-1}/{spec["steps"]}',flush=True)
        if viewer:
            viewer.begin_frame((len(states)-1)*spec['dt']);viewer.log_state(a);viewer.end_frame()
    wp.synchronize()
    wall=time.perf_counter()-start
    args.output.parent.mkdir(parents=True,exist_ok=True)
    arrays={key:np.stack([s[key] for s in states]) for key in fields}
    np.savez_compressed(args.output.with_suffix('.npz'),**arrays,metadata=np.asarray(json.dumps({'spec':spec,'groups':groups,'source_sha':sha,'iterations':args.iterations})))
    minimum_particle=float(arrays['particle_q'][...,2].min())
    ids=model.tet_indices.numpy();dm=model.tet_poses.numpy()
    points=arrays['particle_q'][:,ids]
    minimum_det=float(np.linalg.det((points[:,:,1:]-points[:,:,:1]).swapaxes(-1,-2)@dm).min())
    minimum_body=float('inf')
    body_minima=np.full(model.body_count,np.inf)
    shape_body=model.shape_body.numpy();shape_type=model.shape_type.numpy();scale=model.shape_scale.numpy();xf=model.shape_transform.numpy();com=model.body_com.numpy()
    for i,body in enumerate(shape_body):
        if body < 0:continue
        if int(shape_type[i]) == int(newton.GeoType.BOX):
            local=[np.array([x,y,z])*scale[i] for x in (-1,1) for y in (-1,1) for z in (-1,1)];radius=0
        elif int(shape_type[i]) == int(newton.GeoType.CAPSULE):
            local=[np.array([0,0,-scale[i,1]]),np.array([0,0,scale[i,1]])];radius=scale[i,0]
        else:raise ValueError('Fixture validator does not support this shape')
        for pose in arrays['body_q'][:,body]:
            for p in local:
                origin=xf[i,:3]+np_rotate(xf[i,3:],p)
                world=pose[:3]+np_rotate(pose[3:],origin)
                minimum_body=min(minimum_body,float(world[2]-radius))
                body_minima[body]=min(body_minima[body],float(world[2]-radius))
    for entry in groups:
        if entry['particle_end']>entry['particle_start']:
            entry['minimum_surface_height']=float(arrays['particle_q'][:,entry['particle_start']:entry['particle_end'],2].min())
            activation=spec['plane']['activation_radius']+spec['plane']['rigid_margin']
        else:
            entry['minimum_surface_height']=float(body_minima[entry['body_start']:entry['body_end']].min())
            activation=spec['plane']['rigid_margin']
        entry['contact_activation_distance']=activation
        entry['entered_ground_activation_band']=entry['minimum_surface_height'] <= activation+1e-4
    report={'status':'REFERENCE_EXECUTED','solver':'VBD_OFFLINE_REFERENCE','model_checkpoint':None,'source_sha':sha,'asset_sha256':asset_sha,'spec':spec,'iterations':args.iterations,'steps':len(states)-1,'dt':spec['dt'],'wall_seconds':wall,'groups':groups,'particles':model.particle_count,'bodies':model.body_count,'joints':model.joint_count,'minimum_particle_height':minimum_particle,'minimum_body_surface_height':minimum_body,'minimum_detF':minimum_det,'scope':'Ground-contact reference fixture. Not learned inference or full teacher convergence acceptance; self-contact disabled. Objects start separated.'}
    report['geometry_checks_pass']=minimum_particle >= 0 and minimum_body >= 0 and minimum_det >= .05
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    if viewer:
        if args.screenshot and viewer.is_running():
            from PIL import Image
            args.screenshot.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(viewer.get_frame(render_ui=True).numpy()).save(args.screenshot)
        viewer.close()
    print(json.dumps(report,indent=2))
    if len(states)-1 != spec['steps'] or not report['geometry_checks_pass']:
        raise SystemExit(1)


if __name__=='__main__':main()
