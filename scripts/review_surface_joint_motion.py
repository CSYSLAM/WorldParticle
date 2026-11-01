"""Review complete native gripper lifting offline, using task-scale gates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_prefix.with_suffix('.json')
    if output.exists():
        raise FileExistsError('Preserve previous motion reviews')
    report = json.loads(args.native_report.read_text())
    assert report['demo'] in ('vbd.example_vbd_gripper_soft_triangle', 'vbd.example_vbd_gripper_soft_grid')
    assert report['full_vbd_prediction_calls'] == report['teacher_trajectory_reads'] == 0
    assert report['weighted_surface_joint_path']
    with np.load(args.native_report.with_suffix('.npz'), allow_pickle=False) as native:
        steps = native['physical_substep']
        particles = native['particle_position'].astype(np.float64)
        poses = native['body_pose'].astype(np.float64)
        velocity = native['particle_velocity'].astype(np.float64)
    assert np.array_equal(steps, np.arange(report['physical_substeps']+1))
    assert np.isfinite(particles).all() and np.isfinite(poses).all() and np.isfinite(velocity).all()
    with np.load(args.reference, allow_pickle=False) as teacher:
        metadata = json.loads(str(teacher['metadata']))
        assert metadata['official_demo'] == report['demo'] and metadata['reference_final_check'] == 'PASS'
        n = metadata['particle_count']; b = metadata['body_count']
        reference = teacher['x'][:len(steps), :n]
        rest = teacher['rest_x'][:n]; triangles = teacher['triangles']
    assert particles.shape == reference.shape == (len(steps), n, 3)
    assert poses.shape == (len(steps), b, 7)
    time = steps*metadata['dt']
    # Both source controllers have reached their final target well before the
    # last physical second. Require continued holding, not one high endpoint.
    hold = time >= max(0., metadata['teacher_substeps']*metadata['dt']-1.)
    mean_z = particles[:, :, 2].mean(-1)
    reference_z = reference[:, :, 2].mean(-1)
    edges = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=-1), axis=0)
    rest_lengths = np.linalg.norm(rest[edges[:, 1]]-rest[edges[:, 0]], axis=-1)
    assert (rest_lengths > 0).all()
    model_ratio = np.linalg.norm(particles[-1, edges[:, 1]]-particles[-1, edges[:, 0]], axis=-1)/rest_lengths
    reference_ratio = np.linalg.norm(reference[-1, edges[:, 1]]-reference[-1, edges[:, 0]], axis=-1)/rest_lengths
    desired = '3' if report['demo'].endswith('triangle') else '2'
    checks = {
        'complete_authored_episode': report['status'] == 'INFERENCE_EXECUTED' and report['physical_substeps'] == metadata['teacher_substeps'],
        'original_test_final': report['original_test_final'] == 'PASS',
        'mesh_actually_rises_by_at_least_0p1m': bool(mean_z[-1]-mean_z[0] > .1),
        'mesh_stays_above_original_0p3m_height_during_last_second': bool(hold.any() and (mean_z[hold] > .3).all()),
        'intended_face_or_edge_rows_really_loaded': report['maximum_active_soft_feature_rows'][desired] > 0,
        'no_final_edge_collapse_or_fourfold_stretch': bool((model_ratio > .25).all() and (model_ratio < 4.).all()),
    }
    # Edge limits are deliberately broad task sanity bounds, not a material
    # accuracy test. Actual deformation and jaw/mesh alignment need the
    # separate same-camera visual review. Trajectory RMS is diagnostic only.
    result = {
        'status': 'FULL_SURFACE_JOINT_MOTION_REVIEW_PASS' if all(checks.values()) else 'SURFACE_JOINT_MOTION_REVIEW_REQUIRED',
        'demo': report['demo'], 'checkpoint_sha256': report['checkpoint_sha256'],
        'physical_seconds': report['physical_seconds'], 'checks': checks,
        'model_mesh_mean_height_initial_final_m': [float(mean_z[0]), float(mean_z[-1])],
        'reference_mesh_mean_height_initial_final_m': [float(reference_z[0]), float(reference_z[-1])],
        'model_last_second_mean_height_range_m': [float(mean_z[hold].min()), float(mean_z[hold].max())] if hold.any() else None,
        'model_mesh_mean_rise_m': float(mean_z[-1]-mean_z[0]),
        'reference_mesh_mean_rise_m': float(reference_z[-1]-reference_z[0]),
        'model_final_edge_length_ratio_range': [float(model_ratio.min()), float(model_ratio.max())],
        'reference_final_edge_length_ratio_range': [float(reference_ratio.min()), float(reference_ratio.max())],
        'particle_position_rms_difference_m_diagnostic_only': float(np.sqrt(np.square(particles-reference).sum(-1).mean())),
        'maximum_active_soft_feature_rows': report['maximum_active_soft_feature_rows'],
        'offline_reference_reads': 1, 'teacher_trajectory_reads_during_native_prediction': 0,
        'new_optimizer_updates': 0, 'new_training_admissions': 0,
        'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                          (args.native_report, args.native_report.with_suffix('.npz'), args.reference, Path(__file__))},
        'scope': 'Complete task-scale gripper lifting and continued holding. Broad edge limits only exclude gross collapse or explosion; same-camera deformation review is separate. No exact-trajectory gate, general contact guarantee or physical realtime claim.',
    }
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    axes[0].plot(time, mean_z, label='Shared model mesh mean')
    axes[0].plot(time, reference_z, '--', label='Offline VBD mesh mean')
    axes[0].axhline(.3, color='black', linestyle=':', label='Original task minimum')
    axes[0].set(ylabel='Height [m]', title=report['demo']); axes[0].legend()
    for body in range(b):
        axes[1].plot(time, poses[:, body, 2], label=f'Model body {body}')
    axes[1].set(xlabel='Physical time [s]', ylabel='Body origin height [m]'); axes[1].legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_prefix.with_suffix('.png'), dpi=150); plt.close(figure)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
