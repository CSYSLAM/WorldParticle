"""Review a suspended rod tree's fixed boundary, connectivity and gravity sag."""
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
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    target = args.output_prefix.with_suffix('.json')
    if target.exists(): raise FileExistsError(target)
    import numpy as np
    import torch
    from wp_vbd.rod_rows import coordinates
    torch.set_num_threads(1)
    report = json.loads(args.native_report.read_text())
    assert report['demo'] == 'cable.example_cable_y_junction'
    assert report['full_vbd_prediction_calls'] == report['teacher_trajectory_reads'] == 0
    with np.load(args.native_report.with_suffix('.npz'), allow_pickle=False) as data:
        steps = data['physical_substep']; pose = data['body_pose'].astype(np.float64)
    assert np.array_equal(steps, np.arange(report['physical_substeps']+1)) and np.isfinite(pose).all()
    with np.load(args.reference, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata'])); n = metadata['body_count']
        reference_x = data['x'][:len(steps), :n]; reference_q = data['q'][:len(steps), :n]
        com = data['body_com']; fixed = metadata['stationary_body_indices']
        joints = data['rod__joints']; rest = data['rest_pose']
        movable = data['mass'] > 0
        anchors = [data['rod__'+name] for name in ('anchor_p', 'anchor_c', 'anchor_qp', 'anchor_qc', 'rod_rest_bend', 'rod_rest_twist')]
    def rotate(q, v): return v+2*np.cross(q[..., :3], np.cross(q[..., :3], v)+q[..., 3:]*v)
    q = pose[..., 3:]; q /= np.linalg.norm(q, axis=-1, keepdims=True)
    model_x = pose[..., :3]+rotate(q, com)
    reference_origin = reference_x-rotate(reference_q, com)
    segment_length = np.linalg.norm(rest[joints[:, 1], :3]-rest[joints[:, 0], :3], axis=-1)
    details = {}; curves = {}
    for name, x, origin, rotation in (('model', model_x, pose[..., :3], q), ('reference', reference_x, reference_origin, reference_q)):
        with torch.no_grad():
            strain = coordinates(torch.as_tensor(origin[:, joints]), torch.as_tensor(rotation[:, joints]),
                                 *(torch.as_tensor(value) for value in anchors), pinned=True).numpy()
        gap = np.linalg.norm(strain[..., :3], axis=-1)/segment_length
        dz = (x[:, movable, 2]-x[0, movable, 2]).mean(-1)
        curves[name+'_mean_dz_m'] = dz; curves[name+'_maximum_anchor_gap_ratio'] = gap.max(-1)
        details[name] = {'maximum_anchor_gap_over_rest_segment_spacing':float(gap.max()),
                         'mean_final_vertical_displacement_m':float(dz[-1]),
                         'maximum_body_displacement_m':float(np.linalg.norm(x-x[:1], axis=-1).max()),
                         'maximum_fixed_position_drift_m':float(np.linalg.norm(origin[:, fixed]-origin[:1, fixed], axis=-1).max())}
    source_sag = -details['reference']['mean_final_vertical_displacement_m']
    assert source_sag > .01, 'This review expects the authored suspended gravity-sag task'
    model_sag = -details['model']['mean_final_vertical_displacement_m']
    pin_rotation_change = 1-np.abs((q[:, fixed]*q[:1, fixed]).sum(-1)).clip(0, 1)
    checks = {'complete_requested_episode': report['status']=='INFERENCE_EXECUTED' and report['physical_substeps']==metadata['teacher_substeps'],
              'original_test_final':report['original_test_final']=='PASS',
              'fixed_position_retained':details['model']['maximum_fixed_position_drift_m']<1e-4,
              'fixed_orientation_retained':bool(pin_rotation_change.max()<1e-10),
              'connected_material_anchors':details['model']['maximum_anchor_gap_over_rest_segment_spacing']<.25,
              'gravity_sag_at_task_scale':bool(.2*source_sag < model_sag < 5*source_sag)}
    result = {'status':'FULL_ROD_BRANCH_MOTION_REVIEW_PASS' if all(checks.values()) else 'ROD_BRANCH_MOTION_REVIEW_REQUIRED',
              'demo':report['demo'], 'checkpoint_sha256':report['checkpoint_sha256'], 'checks':checks, 'geometry_and_motion':details,
              'physical_seconds':report['physical_seconds'],
              'body_COM_position_rms_difference_m_diagnostic_only':float(np.sqrt(np.square(model_x-reference_x).sum(-1).mean())),
              'teacher_reads_during_native_prediction':0, 'offline_reference_reads':1, 'new_optimizer_updates':0, 'new_training_admissions':0,
              'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.native_report,args.native_report.with_suffix('.npz'),args.reference,Path(__file__))},
              'scope':'Broad task-level gravity sag, fixed boundary, connected anchors and source task checks. No trajectory match requirement, other cable admission, selected training or realtime claim.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    for name in ('model', 'reference'):
        axes[0].plot(steps*metadata['dt'], curves[name+'_mean_dz_m'], label=name)
        axes[1].plot(steps*metadata['dt'], curves[name+'_maximum_anchor_gap_ratio'], label=name)
    axes[0].set(ylabel='Mean vertical displacement [m]', title='Suspended Y: task-scale sag and material connectivity')
    axes[1].set(xlabel='Physical time [s]', ylabel='Maximum anchor gap / segment length')
    for axis in axes: axis.legend()
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_prefix.with_suffix('.png'), dpi=150); plt.close(figure)
    target.write_text(json.dumps(result, indent=2)+'\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
