"""Render recorded mixed poses with the native assets and camera, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--seconds', nargs='+', type=float, default=[2., 5.])
    parser.add_argument('--output-prefix', type=Path, required=True)
    parser.add_argument('--frame-selected-times', action='store_true', help='Use one fixed camera containing both recorded configurations at all selected times')
    args = parser.parse_args()
    if args.output_prefix.with_suffix('.json').exists(): raise FileExistsError('Preserve visual evidence')
    import numpy as np
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    report = json.loads(args.native_report.read_text())
    assert report['status'] == 'INFERENCE_EXECUTED' and report['failure'] is None
    assert report['full_vbd_prediction_calls'] == report['teacher_trajectory_reads'] == 0
    with np.load(args.reference, allow_pickle=False) as teacher:
        metadata = json.loads(str(teacher['metadata']))
        n = metadata['particle_count']; b = metadata['body_count']; com = teacher['body_com'][n:n+b]
        body_radius = teacher['body_radius'][n:n+b]
        steps = [int(round(second/metadata['dt'])) for second in args.seconds]
        assert all(0 <= step <= report['physical_substeps'] for step in steps)
        reference_particles = teacher['x'][steps, :n]
        x = teacher['x'][steps, n:n+b]; q = teacher['q'][steps, n:n+b]
        origin = x-com-2*np.cross(q[..., :3], np.cross(q[..., :3], com)+q[..., 3:]*com)
        reference_pose = np.concatenate((origin, q), -1).astype(np.float32)
    with np.load(args.native_report.with_suffix('.npz'), allow_pickle=False) as native:
        selected = [int(np.flatnonzero(native['physical_substep'] == step)[0]) for step in steps]
        model_particles = native['particle_position'][selected] if 'particle_position' in native else np.empty((len(selected),0,3),np.float32)
        model_pose = native['body_pose'][selected]
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    viewer = newton.viewer.ViewerGL(width=1600, height=900, vsync=False)
    viewer.renderer.set_title('OFFLINE recorded poses | VBD and shared model')
    example, _, _ = make_example(report['demo'], reference=False, viewer=viewer, preserve_defaults=True)
    camera = None
    if args.frame_selected_times:
        if n:
            low = np.minimum(reference_particles.min((0, 1)), model_particles.min((0, 1)))
            high = np.maximum(reference_particles.max((0, 1)), model_particles.max((0, 1)))
        else:
            def centers(pose):
                q=pose[...,3:].astype(np.float64);q/=np.linalg.norm(q,axis=-1,keepdims=True)
                return pose[...,:3]+com+2*np.cross(q[...,:3],np.cross(q[...,:3],com)+q[...,3:]*com)
            ref_centers,model_centers=centers(reference_pose),centers(model_pose)
            low = np.minimum((ref_centers-body_radius[None,:,None]).min((0,1)),(model_centers-body_radius[None,:,None]).min((0,1)))
            high = np.maximum((ref_centers+body_radius[None,:,None]).max((0,1)),(model_centers+body_radius[None,:,None]).max((0,1)))
        center = .5*(low+high)
        distance = max(.8, 1.5*float((high-low).max()))
        position = [float(center[0]), float(center[1]-distance), float(center[2]+distance*np.tan(np.deg2rad(20.)))]
        viewer.set_camera(wp.vec3(*position), -20., 90.)
        camera = {'position': position, 'pitch_degrees': -20., 'yaw_degrees': 90., 'fov_degrees': viewer.camera.fov}
    def forbidden(*unused, **kwargs): raise AssertionError('No dynamics in offline rendering')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    frames = []
    try:
        for index, second in enumerate(args.seconds):
            pair = []
            for particles, pose in ((reference_particles, reference_pose), (model_particles, model_pose)):
                if n: example.state_0.particle_q.assign(particles[index].astype(np.float32))
                example.state_0.body_q.assign(pose[index]); example.sim_time = second
                example.render(); example.render()
                pair.append(viewer.get_frame(render_ui=False).numpy().copy())
            frames.append(pair)
    finally: viewer.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(frames), 2, figsize=(16, 4.8*len(frames)), squeeze=False, constrained_layout=True)
    for row, (second, pair) in enumerate(zip(args.seconds, frames)):
        for column, (title, frame) in enumerate(zip(('Offline VBD reference', 'Recorded shared-model inference'), pair)):
            axes[row, column].imshow(frame); axes[row, column].set_title(f'{title} | {second:g} s')
            axes[row, column].axis('off')
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_prefix.with_suffix('.png'), dpi=140); plt.close(figure)
    result = {'status': 'OFFLINE_MIXED_SAME_CAMERA_RENDERED', 'demo': report['demo'],
              'checkpoint_sha256': report['checkpoint_sha256'], 'physical_seconds': args.seconds,
              'original_asset': True, 'original_camera': not args.frame_selected_times,
              'shared_camera_at_all_selected_times': True, 'fitted_camera': camera,
              'full_vbd_calls_during_render': 0,
              'model_execution_during_render': False, 'offline_teacher_reads': 1,
              'teacher_reads_during_native_prediction': 0, 'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.native_report, args.native_report.with_suffix('.npz'), args.reference, Path(__file__))},
              'scope': 'Offline same-camera visualization of recorded cloth and rigid poses; native execution is documented separately. This is not live inference or physical realtime.'}
    args.output_prefix.with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
