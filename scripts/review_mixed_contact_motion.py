"""Review autonomous bag lifting offline, without a trajectory matching gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def rotate(q, vector):
    return vector + 2 * np.cross(q[..., :3], np.cross(q[..., :3], vector) + q[..., 3:] * vector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    parser.add_argument('--settle-seconds', type=float, default=2.)
    args = parser.parse_args()
    output = args.output_prefix.with_suffix('.json')
    if output.exists():
        raise FileExistsError('Preserve prior motion reviews')
    report = json.loads(args.native_report.read_text())
    assert report['full_vbd_prediction_calls'] == report['teacher_trajectory_reads'] == 0
    assert args.settle_seconds > 0
    with np.load(args.native_report.with_suffix('.npz'), allow_pickle=False) as native:
        steps = native['physical_substep']
        particles = native['particle_position'].astype(np.float64)
        pose = native['body_pose'].astype(np.float64)
    assert np.array_equal(steps, np.arange(report['physical_substeps'] + 1))
    with np.load(args.reference, allow_pickle=False) as teacher:
        metadata = json.loads(str(teacher['metadata']))
        assert metadata['official_demo'] == report['demo'] and metadata['reference_final_check'] == 'PASS'
        n = metadata['particle_count']; b = metadata['body_count']
        reference_x = teacher['x'][:len(steps)]
        reference_q = teacher['q'][:len(steps), n:n+b]
        com = teacher['body_com'][n:n+b]
        radius = teacher['body_radius'][n:n+b]
        object_id = teacher['object_id'][:n]
        movable = teacher['movable'][:n]
        rest = teacher['rest_x'][:n]
        triangles = teacher['triangles']
    assert particles.shape == (len(steps), n, 3) and pose.shape == (len(steps), b, 7)
    assert np.isfinite(particles).all() and np.isfinite(pose).all()
    q = pose[..., 3:]
    assert (np.linalg.norm(q, axis=-1) > 1e-12).all()
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    body_com = pose[..., :3] + rotate(q, com)
    reference_origin = reference_x[:, n:n+b] - rotate(reference_q, com)
    dt = metadata['dt']; time = steps * dt
    full_steps = metadata['teacher_substeps']
    settle = min(int(round(args.settle_seconds / dt)), len(steps)-1)
    material_objects = np.unique(object_id)
    # Material connectivity, rather than proximity between bodies, owns each
    # bag. A body is assigned to the closest authored bag in the horizontal
    # plane, so both six separate bags and a single shared bag are supported.
    centers = np.asarray([rest[object_id == key, :2].mean(0) for key in material_objects])
    bag_for_body = ((pose[0, :, None, :2] - centers[None])**2).sum(-1).argmin(-1)
    body_lift = pose[-1, :, 2] - pose[settle, :, 2]
    reference_lift = reference_origin[-1, :, 2] - reference_origin[settle, :, 2]
    bags = []; pin_lift = []; contained = []; bottom = []
    for key in material_objects:
        mask = object_id == key; pins = mask & ~movable
        if not pins.any():
            raise ValueError('The bag lift review requires authored pinned particles')
        rise = float((particles[-1, pins, 2] - particles[settle, pins, 2]).mean())
        pin_lift.append(rise)
        bottom.append(particles[:, mask, 2].min(-1))
        bags.append({'material_object': int(key), 'pin_lift_m': rise,
                     'bottom_lift_m': float(bottom[-1][-1] - bottom[-1][settle])})
    pin_lift = np.asarray(pin_lift)
    for body, bag in enumerate(bag_for_body):
        cloth = particles[-1, object_id == material_objects[bag]]
        low = cloth.min(0) - radius[body]
        high = cloth.max(0) + radius[body]
        contained.append(bool(((body_com[-1, body] >= low) & (body_com[-1, body] <= high)).all()))
    # 20% of the imposed lift is a task-scale movement requirement. We do not
    # compare individual positions, rotations, oscillation phases or folds.
    lifted = body_lift > .2 * pin_lift[bag_for_body]
    required = max(1, b-1)
    complete = report['status'] == 'INFERENCE_EXECUTED' and report['physical_substeps'] == full_steps
    checks = {
        'complete_authored_episode': complete,
        'original_test_final': report['original_test_final'] == 'PASS',
        'nonzero_imposed_lift': bool((pin_lift > .01).all()),
        'bodies_move_up_with_bag': bool(lifted.sum() >= required),
        'bodies_remain_at_bag_scale': bool(np.sum(contained) >= required),
        'bag_bottom_moves_up': bool(all(bag['bottom_lift_m'] > .2*bag['pin_lift_m'] for bag in bags)),
    }
    passed = all(checks.values())
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    rest_edge = np.linalg.norm(rest[edges[:, 1]]-rest[edges[:, 0]], axis=-1)
    shape_diagnostics = {}
    for name, positions in (('model', particles[-1]), ('reference', reference_x[-1, :n])):
        ratio = np.linalg.norm(positions[edges[:, 1]]-positions[edges[:, 0]], axis=-1)/rest_edge
        shape_diagnostics[name+'_final_triangle_edge_length_ratio_quantiles'] = np.quantile(ratio, [.01, .5, .99, 1.]).tolist()
    result = {
        'status': 'FULL_MIXED_MOTION_REVIEW_PASS' if passed else 'MIXED_MOTION_REVIEW_REQUIRED',
        'demo': report['demo'], 'checkpoint_sha256': report['checkpoint_sha256'],
        'physical_seconds': report['physical_seconds'], 'checks': checks,
        'body_origin_lift_m': body_lift.tolist(), 'reference_body_origin_lift_m': reference_lift.tolist(),
        'body_origin_height_final_m': pose[-1, :, 2].tolist(),
        'reference_body_origin_height_final_m': reference_origin[-1, :, 2].tolist(),
        'body_lift_relative_to_pin_lift': np.divide(body_lift, pin_lift[bag_for_body], out=np.zeros_like(body_lift), where=pin_lift[bag_for_body] != 0).tolist(),
        'lifted_body_count': int(lifted.sum()), 'required_body_count': required,
        'bodies_within_final_bag_bounds_plus_shape_radius': contained, 'bags': bags,
        'cloth_shape_diagnostics_only': shape_diagnostics,
        'body_com_position_rms_difference_m': float(np.sqrt(np.square(body_com-reference_x[:, n:n+b]).sum(-1).mean())),
        'offline_reference_reads': 1, 'teacher_trajectory_reads_during_native_prediction': 0,
        'new_optimizer_updates': 0, 'new_training_admissions': 0,
        'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                          (args.native_report, args.native_report.with_suffix('.npz'), args.reference, Path(__file__))},
        'scope': 'Task-scale motion, bag containment and actual lifting. Trajectory RMS is diagnostic only. A partial episode cannot pass; this does not certify new training, other demos or physical realtime.',
    }
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for body in range(b):
        line, = axes[0].plot(time, pose[:, body, 2], label=f'model body {body}')
        axes[0].plot(time, reference_origin[:, body, 2], '--', color=line.get_color(), alpha=.6)
    for bag, curve in enumerate(bottom):
        axes[1].plot(time, curve, label=f'model bag {bag} bottom')
    for axis in axes:
        axis.axvline(args.settle_seconds, color='black', linestyle=':', label='lift begins')
        axis.set(ylabel='Height [m]'); axis.legend(fontsize=7, ncol=3)
    axes[0].set(title='Rigid body height: model (solid), offline VBD (dashed)')
    axes[1].set(xlabel='Physical time [s]', title='Bag motion, independent of trajectory matching')
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_prefix.with_suffix('.png'), dpi=150); plt.close(figure)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
