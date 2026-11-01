"""Offline equal-time task diagnostics for the prescribed rotating conveyor."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', default='shared_prescribed_v30')
    args = parser.parse_args()
    directory = ROOT / 'reports' / args.stage
    report_path = directory / 'conveyor_120.json'
    report = json.loads(report_path.read_text())
    native_path = report_path.with_suffix('.npz')
    reference_path = ROOT / '.local/prescribed_motion_v30/conveyor_authored.npz'
    with np.load(reference_path, allow_pickle=False) as reference:
        com = reference['body_com'].copy()
        target = reference['x'].copy()
        target_belt = reference['history__joint_angle_prev'][:, 0].copy()
        metadata = json.loads(str(reference['metadata']))
        bags = np.flatnonzero(reference['source__body_flags'] == 1)
    with np.load(native_path, allow_pickle=False) as native:
        pose = native['body_pose'].astype(np.float64)
        assert np.array_equal(native['physical_substep'], np.arange(len(target)))
        model_belt = native['joint_angle_prev'].reshape(len(target), -1)[:, 0].copy()
    assert pose.shape[:2] == target.shape[:2]
    q = pose[..., 3:]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    vector = q[..., :3]
    rotated_com = com + 2 * np.cross(vector, np.cross(vector, com) + q[..., 3:] * com)
    model = pose[..., :3] + rotated_com
    seconds = np.arange(len(target)) * metadata['dt']
    curves = {}
    for name, points in [('model', model), ('recorded_vbd', target)]:
        xy = points[:, bags, :2]
        angle = np.unwrap(np.arctan2(xy[..., 1], xy[..., 0]), axis=0)
        travel = angle - angle[0]
        radius = np.linalg.norm(xy, axis=-1)
        curves[name] = (travel, radius)
    diagnostics = {}
    for name, (travel, radius) in curves.items():
        diagnostics[name] = {
            'final_angular_travel_by_body_rad': travel[-1].tolist(),
            'final_mean_angular_travel_rad': float(travel[-1].mean()),
            'positive_travel_body_count': int((travel[-1] > 0).sum()),
            'radius_range_m': [float(radius.min()), float(radius.max())],
        }
    moving = curves['model'][0][-1] > 0.01
    finite = bool(np.isfinite(model).all())
    original = report['original_test_final'] == 'PASS'
    # The original test checks confinement, not transport. Report positive
    # transport explicitly; trajectory RMS remains diagnostic, with no gate.
    task_pass = original and finite and bool(moving.all())
    result = {
        'status': 'APPROXIMATE_TRANSPORT_TASK_PASS' if task_pass else 'TRANSPORT_REVIEW_REQUIRED',
        'checkpoint_sha256': report['checkpoint_sha256'],
        'physical_seconds': float(seconds[-1]),
        'original_test_final': report['original_test_final'],
        'dynamic_body_ids': bags.tolist(),
        'all_bodies_transport_in_commanded_direction': bool(moving.all()),
        'minimum_angular_motion_used_to_exclude_freeze_rad': 0.01,
        'behavior': diagnostics,
        'final_belt_angle_rad': {'model': float(model_belt[-1]), 'recorded_vbd': float(target_belt[-1])},
        'dynamic_com_position_rms_difference_m': float(np.sqrt(np.square(model[:, bags] - target[:, bags]).sum(-1).mean())),
        'angular_travel_rms_difference_rad': float(np.sqrt(np.square(curves['model'][0] - curves['recorded_vbd'][0]).mean())),
        'inputs_sha256': {'native_report': sha(report_path), 'native_poses': sha(native_path), 'recorded_reference': sha(reference_path)},
        'reference_reads_in_this_offline_analysis': 1,
        'teacher_trajectory_reads_during_native_prediction': report['teacher_trajectory_reads'],
        'scope': 'Equal-time task and motion review. Approximate physical behavior is the user acceptance target; trajectory differences do not impose exact matching. This short authored setting does not establish generalization or realtime.',
    }
    probes = {}
    for name in ('zero_belt_30', 'zero_friction_30'):
        probe_report = json.loads((directory / (name + '.json')).read_text())
        assert probe_report['checkpoint_sha256'] == report['checkpoint_sha256']
        assert probe_report['test_final'] == 'PASS' and probe_report['failure'] is None
        assert probe_report['full_vbd_calls'] == probe_report['trajectory_files_read'] == 0
        with np.load(directory / (name + '.npz'), allow_pickle=False) as probe:
            indices = probe['physical_substep'].astype(int)
            points = probe['body_pose'][:, bags, :3].astype(float)
        default_points = pose[indices][:, bags, :3]
        changes = []
        for points_at_time in (default_points, points):
            angle = np.unwrap(np.arctan2(points_at_time[..., 1], points_at_time[..., 0]), axis=0)
            changes.append(float((angle[-1] - angle[0]).mean()))
        probes[name] = {
            'physical_seconds': probe_report['physical_seconds'],
            'applied_parameters': probe_report['applied_parameters'],
            'default_mean_angular_travel_rad': changes[0],
            'probe_mean_angular_travel_rad': changes[1],
            'maximum_body_origin_position_difference_m': float(np.linalg.norm(default_points - points, axis=-1).max()),
            'original_test_final': probe_report['test_final'],
            'probe_report_sha256': sha(directory / (name + '.json')),
            'motion_reduced_when_drive_or_friction_removed': changes[1] < changes[0],
        }
    result['separate_parameter_probes'] = probes
    result['parameter_response_review'] = 'PASS' if all(probe['motion_reduced_when_drive_or_friction_removed'] for probe in probes.values()) else 'REVIEW'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for name, points in [('model', model), ('recorded_vbd', target)]:
        style = '-' if name == 'model' else '--'
        for body in bags:
            axes[0].plot(points[:, body, 0], points[:, body, 1], style, color='C0' if name == 'model' else 'C1', alpha=.55, linewidth=.7, label=name if body == bags[0] else None)
        travel, radius = curves[name]
        axes[1].plot(seconds, travel.mean(-1), style, label=name)
        axes[1].fill_between(seconds, travel.min(-1), travel.max(-1), alpha=.12)
        axes[2].plot(seconds, radius.mean(-1), style, label=name)
        axes[2].fill_between(seconds, radius.min(-1), radius.max(-1), alpha=.12)
    axes[0].set(xlabel='COM x [m]', ylabel='COM y [m]', title='18 bag trajectories', aspect='equal')
    axes[1].set(xlabel='Physical time [s]', ylabel='Angular travel [rad]', title='Mean and full body range')
    axes[2].set(xlabel='Physical time [s]', ylabel='Radius [m]', title='Radial confinement')
    for axis in axes: axis.legend()
    figure.savefig(directory / 'conveyor_behavior.png', dpi=160)
    plt.close(figure)
    (directory / 'conveyor_behavior.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
