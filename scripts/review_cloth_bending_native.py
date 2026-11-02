"""Review full falling/landing/settling cloth behavior without pose matching."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    target = args.output_prefix.with_suffix('.json')
    if target.exists():
        raise FileExistsError(target)
    import numpy as np
    report = json.loads(args.native_report.read_text())
    assert report['demo'] == 'cloth.example_cloth_bending'
    assert report['full_vbd_prediction_calls'] == report['teacher_trajectory_reads'] == 0
    with np.load(args.reference, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
        count = metadata['particle_count']
        reference_x, reference_v = data['x'][:, :count], data['v'][:, :count]
        faces = data['triangles']
    with np.load(args.native_report.with_suffix('.npz')) as data:
        steps = data['physical_substep']
        positions, velocity = data['particle_position'].astype(float), data['particle_velocity'].astype(float)
    assert np.array_equal(steps, np.arange(report['physical_substeps']+1))
    finite = bool(np.isfinite(positions).all() and np.isfinite(velocity).all())
    assert len(positions) <= len(reference_x)
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=-1), axis=0)
    rest = np.linalg.norm(reference_x[0, edges[:, 1]]-reference_x[0, edges[:, 0]], axis=-1)
    ratio = np.linalg.norm(positions[:, edges[:, 1]]-positions[:, edges[:, 0]], axis=-1)/rest[None]
    dt = metadata['dt']
    witness = min(round(1/dt), len(positions)-1)
    drop = float((positions[0, :, 2]-positions[witness, :, 2]).mean())
    final_speed_component = float(np.abs(velocity[-1]).max())
    checks = {
        'complete_six_second_episode': report['status'] == 'INFERENCE_EXECUTED' and report['physical_substeps'] == metadata['teacher_substeps'] == 3600,
        'original_final_after_six_seconds': report['original_test_final'] == 'PASS',
        'authored_shape_contact_feature_eligibility': report.get('authored_shape_contact_feature_eligibility_preserved') is True and report.get('self_shape_full_surface') is False,
        'finite_native_state_and_velocity': finite,
        'visible_gravity_fall_by_one_second': 3 < drop < 7,
        'settles_near_ground': -.2 < float(positions[-1, :, 2].mean()) < 2.,
        'no_catastrophic_ground_penetration': float(positions[:, :, 2].min()) > -.2,
        'final_speed_component_below_source_half_m_s': final_speed_component < .5,
        'material_edges_remain_plausible': bool(((ratio > .5) & (ratio < 2.)).all()),
        'horizontal_drift_within_source_task': bool((np.abs(positions[-1, :, :2]) < 5).all()),
    }
    result = {
        'status': 'FULL_CLOTH_BENDING_TASK_REVIEW_PASS' if all(checks.values()) else 'CLOTH_BENDING_TASK_REVIEW_REQUIRED',
        'checkpoint_sha256': report['checkpoint_sha256'], 'checks': checks,
        'mean_vertical_drop_at_one_second_m': drop,
        'final_mean_height_m': float(positions[-1, :, 2].mean()),
        'reference_final_mean_height_m': float(reference_x[-1, :, 2].mean()),
        'minimum_whole_episode_height_m': float(positions[:, :, 2].min()),
        'final_maximum_velocity_component_m_s': final_speed_component,
        'whole_episode_edge_length_ratio_min_max': [float(ratio.min()), float(ratio.max())],
        'position_RMS_difference_m_diagnostic_only': float(np.sqrt(np.square(positions-reference_x[:len(positions)]).sum(-1).mean())),
        'maximum_active_self_rows_by_kind': report.get('maximum_active_self_rows_by_kind'),
        'new_optimizer_updates': 0, 'new_training_admissions': 0,
        'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                          (args.native_report, args.native_report.with_suffix('.npz'), args.reference, Path(__file__))},
        'scope': 'Gravity fall, landing, settling, material scale and original task checks. Broad task thresholds were declared before reading full model output. Pointwise trajectory error is diagnostic only; no claim of loaded self learning, arbitrary material generalization or realtime.',
    }
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for name, x, v, style in (('model', positions, velocity, '-'), ('reference', reference_x, reference_v, '--')):
        time = np.arange(len(x))*dt
        axes[0, 0].plot(time, x[:, :, 2].mean(-1), style, label=name)
        axes[0, 1].plot(time, np.linalg.norm(v, axis=-1).max(-1), style, label=name)
        for axis, coordinates in ((axes[1, 0], [0, 2]), (axes[1, 1], [0, 1])):
            points = x[-1][:, coordinates]
            axis.add_collection(LineCollection(points[edges], colors='C0' if name == 'model' else 'C1', linestyles=style, alpha=.8, label=name))
            axis.autoscale_view()
            axis.set_aspect('equal', adjustable='datalim')
    axes[0, 0].set(xlabel='Time [s]', ylabel='Mean height [m]', title='Gravity fall and settling')
    axes[0, 1].set(xlabel='Time [s]', ylabel='Maximum speed [m/s]', title='Complete dynamic response')
    axes[1, 0].set(xlabel='X [m]', ylabel='Z [m]', title='Final material edges')
    axes[1, 1].set(xlabel='X [m]', ylabel='Y [m]', title='Final plan view')
    for axis in axes.flat:
        axis.legend()
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_prefix.with_suffix('.png'), dpi=150)
    plt.close(figure)
    target.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
