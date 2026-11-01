"""Offline short-horizon review of all 100 authored URDF worlds."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / 'reports/packed_world_v32'
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--native-report',type=Path,default=directory/'native_100_worlds_60.json');parser.add_argument('--expected-steps',type=int,default=600);parser.add_argument('--output-prefix',type=Path,default=directory/'transfer_0p6s');args=parser.parse_args()
    native_path = args.native_report.with_suffix('.npz')
    report_path = args.native_report
    if args.output_prefix.with_suffix('.json').exists():raise FileExistsError('Preserve previous offline reviews')
    count=args.expected_steps+1
    report = json.loads(report_path.read_text())
    assert report['status'] == 'INFERENCE_EXECUTED' and report['failure'] is None
    assert report['packed_world_count'] == 100 and report['native_body_count'] == 1300
    assert report['physical_substeps'] == args.expected_steps and report['full_vbd_prediction_calls'] == report['teacher_trajectory_reads'] == 0
    with np.load(native_path, allow_pickle=False) as native:
        steps = native['physical_substep']; pose = native['body_pose'].astype(np.float64)
        assert np.array_equal(steps, np.arange(count)) and np.isfinite(pose).all()
    teacher_path = ROOT / '.local/packed_world_v32/urdf_authored.npz'
    with np.load(teacher_path, allow_pickle=False) as reference:
        x = reference['x'][:count]; q = reference['q'][:count]; com = reference['body_com']
        metadata = json.loads(str(reference['metadata']))
    native_q = pose[..., 3:]; native_q /= np.linalg.norm(native_q, axis=-1, keepdims=True)
    native_x = pose[..., :3] + com + 2 * np.cross(native_q[..., :3], np.cross(native_q[..., :3], com) + native_q[..., 3:] * com)
    roots = np.arange(100) * 13; model_z = pose[:, roots, 2]
    ref_origin = x - com - 2 * np.cross(q[..., :3], np.cross(q[..., :3], com) + q[..., 3:] * com)
    reference_z = ref_origin[:, roots, 2]
    drop = model_z[0] - model_z[-1]
    review = bool((drop > .05).all() and (model_z[-1] > .3).all() and (model_z[-1] < .6).all())
    result = {'status': 'SHORT_TRANSFER_MOTION_REVIEW_PASS' if review else 'SHORT_TRANSFER_REVIEW_REQUIRED', 'checkpoint_sha256': report['checkpoint_sha256'], 'physical_seconds': report['physical_seconds'], 'world_count': 100, 'body_count': 1300, 'model_root_height_final_range_m': [float(model_z[-1].min()), float(model_z[-1].max())], 'reference_root_height_final_range_m': [float(reference_z[-1].min()), float(reference_z[-1].max())], 'all_worlds_fall_then_remain_at_standing_scale': review, 'dynamic_com_position_rms_difference_m': float(np.sqrt(np.square(native_x - x).sum(-1).mean())), 'root_height_rms_difference_m': float(np.sqrt(np.square(model_z - reference_z).mean())), 'original_test_final': report['original_test_final'], 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'offline_reference_reads': 1, 'teacher_trajectory_reads_during_native_prediction': 0, 'source_sha256': {'native_report': hashlib.sha256(report_path.read_bytes()).hexdigest(), 'native_poses': hashlib.sha256(native_path.read_bytes()).hexdigest(), 'reference': hashlib.sha256(teacher_path.read_bytes()).hexdigest()}, 'scope': 'Short 0.6-second transfer only. All 100 worlds move under gravity and reach standing-scale height; not full 6-second task acceptance, selected URDF training, arbitrary assets or realtime. Trajectory RMS is diagnostic, not an exact-match gate.'}
    if args.expected_steps==6000:
        result['status']='FULL_NATIVE_TASK_AND_MOTION_REVIEW_PASS' if review and report['original_test_final']=='PASS' else 'FULL_NATIVE_REVIEW_REQUIRED'
        result['scope']='Complete six-second 100-world/1300-body native task on the explicitly named checkpoint. Trajectory differences are offline diagnostics, not exact-match gates. This does not certify a later checkpoint, all 51 demos or physical realtime.'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    time = steps * metadata['dt']
    for name, data, style in [('shared model', model_z, '-'), ('recorded VBD', reference_z, '--')]:
        axis.plot(time, data.mean(-1), style, label=name)
        axis.fill_between(time, data.min(-1), data.max(-1), alpha=.15)
    axis.set(xlabel='Physical time [s]', ylabel='Root body origin height [m]', title='All 100 worlds: mean and full range')
    axis.legend(); figure.savefig(args.output_prefix.with_suffix('.png'), dpi=160); plt.close(figure)
    args.output_prefix.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
