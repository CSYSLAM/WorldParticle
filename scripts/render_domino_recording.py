"""Render a complete Domino Spiral inference tape without advancing dynamics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--geometry-lock', type=Path, help='Use the recorded prospective domino dimensions')
    args = parser.parse_args()
    sidecar = args.output.with_suffix('.video.json')
    for destination in (args.output, sidecar):
        if destination.exists():
            raise FileExistsError(destination)
    report = json.loads(args.recording.read_text())
    if (report['demo'] != 'contacts.example_domino_spiral' or report['frames'] != 300
            or report['status'] != 'INFERENCE_EXECUTED' or report['test_final'] != 'PASS'):
        raise ValueError('A complete independent Domino Spiral recording is required')
    tape = Path(report['trajectory']['path'])
    if not tape.is_absolute():
        tape = ROOT / tape
    with tape.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != report['trajectory']['sha256']:
            raise ValueError('Domino trajectory checksum mismatch')

    from wp_vbd.newton_source import activate_newton_source, newton_revision
    activate_newton_source()
    if report['newton_source']['revision'] != newton_revision():
        raise ValueError('Render with the recording Newton revision')
    import imageio_ffmpeg
    import newton.viewer
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import warp as wp
    from scipy.spatial.transform import Rotation
    from wp_vbd.official import make_example

    fixed_geometry = None
    if args.geometry_lock is not None:
        lock_data = args.geometry_lock.read_bytes()
        fixed_geometry = json.loads(lock_data)
        provenance = json.loads((args.recording.parent / 'prospective_geometry.json').read_text())
        if (fixed_geometry.get('schema') != 'domino_prospective_geometry_v1'
                or hashlib.sha256(lock_data).hexdigest() != provenance['geometry_lock_sha256']
                or fixed_geometry['newton_revision'] != newton_revision()
                or any(provenance.get(key) != value for key, value in fixed_geometry.items())
                or any(report['applied_parameters'][key] != fixed_geometry[key]
                       for key in ('friction', 'contact_stiffness'))):
            raise ValueError('Render with the geometry and contact combination recorded by the model')
        import newton.examples.contacts.example_domino_spiral as domino

        domino.DOMINO_HALF = tuple(fixed_geometry['half_extents_m'])
        domino.DOMINO_DENSITY = fixed_geometry['density_kg_m3']
        domino.DOMINO_SPACING = fixed_geometry['spacing_m']

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    width, height = 1280, 720
    viewer = newton.viewer.ViewerGL(
        width=width, height=height, headless=True, vsync=False,
        enable_cuda_interop=newton.viewer.ViewerGL.CudaInterop.NONE)
    example, _, _ = make_example(report['demo'], reference=False, viewer=viewer)
    viewer.show_ui = False
    viewer.show_joints = False
    viewer.show_contacts = False
    viewer.renderer.draw_fps = False
    viewer.renderer.draw_sky = False
    viewer.renderer.background_color = (.91, .93, .96)
    viewer.set_camera(wp.vec3(1.39, -1.28, 1.68))
    viewer.camera.look_at(np.array([0., 0., 0.]))
    with np.load(tape, allow_pickle=False) as saved:
        if 'frame_sample_indices' in saved:
            indices = saved['frame_sample_indices']
        else:
            indices = np.arange(report['frames'] + 1) * report['substeps_per_frame']
        x, q = saved['x'][indices], saved['q'][indices]
    com = example.model.body_com.numpy()
    if x.shape[1:] != com.shape or len(x) != 301:
        raise ValueError('The saved pose layout differs from the authored asset')
    offsets = np.broadcast_to(com, x.shape).reshape(-1, 3)
    origins = x - Rotation.from_quat(q.reshape(-1, 4)).apply(offsets).reshape(x.shape)
    poses = np.concatenate((origins, q), axis=-1).astype(np.float32)
    tipped = 1. - 2. * np.square(q[..., :2]).sum(axis=-1) < np.sqrt(.5)
    sequence = np.maximum.accumulate(tipped, axis=0).sum(axis=-1)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 23)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(args.output), (width, height), fps=30, codec='libx264', quality=8,
        output_params=['-movflags', '+faststart', '-preset', 'fast', '-threads', '2'])
    writer.send(None)
    try:
        for i, pose in enumerate(poses):
            example.state_0.body_q.assign(pose)
            viewer.begin_frame(i / 60.)
            viewer.log_state(example.state_0)
            viewer.end_frame()
            frame = Image.fromarray(viewer.get_frame(render_ui=False).numpy()[..., :3])
            title = ImageDraw.Draw(frame)
            friction = report.get('applied_parameters', {}).get('friction')
            label = 'Domino Spiral' if friction is None else f'Domino Spiral | friction {friction:g}'
            title.rectangle((0, height-50, width, height), fill=(20, 26, 38))
            title.text((18, height-38), f'{label} | {i / 60.:.2f} s | {sequence[i]}/30 tipped | 0.5x playback',
                       font=font, fill=(246, 248, 253))
            if i in (0, len(poses)-1):
                frame.save(args.output.with_suffix('.poster.png' if i == 0 else '.final.png'))
            writer.send(np.asarray(frame))
        for _ in range(30):
            writer.send(np.asarray(frame))
    finally:
        writer.close()
        viewer.close()
    metadata = {
        'source_inference_report': str(args.recording.resolve()),
        'source_recording_sha256': report['trajectory']['sha256'],
        'checkpoint_sha256': report['checkpoint_sha256'],
        'physical_seconds': report['physical_seconds'],
        'video_frames': len(poses) + 30,
        'playback_fps': 30,
        'tipped': int(sequence[-1]),
        'render_state_interpolation': False,
        'render_simulation_calls': 0,
    }
    if fixed_geometry is not None:
        metadata['geometry_lock_sha256'] = provenance['geometry_lock_sha256']
    sidecar.write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
