"""Compare rigid model rollouts with same-asset native VBD states."""
import argparse
import json
from pathlib import Path

import numpy as np


def upright(quaternions):
    q = quaternions / np.linalg.norm(quaternions, axis=-1, keepdims=True)
    return 1. - 2. * np.square(q[..., :2]).sum(-1)


def toppling(q, dt):
    crossed = upright(q) < np.sqrt(.5)
    onset = [round(float(np.flatnonzero(column)[0] * dt), 6) if column.any() else None
             for column in crossed.T]
    reached = [i for i, value in enumerate(onset) if value is not None]
    leading_count = next((i for i, value in enumerate(onset) if value is None), len(onset))
    return dict(toppled=len(reached), contiguous_toppled=leading_count, first_45deg_seconds=onset)


def describe(demo, x, q, dt):
    if demo == 'contacts.example_domino_spiral':
        return toppling(q, dt)
    up = upright(q)
    travel = np.linalg.norm(x[..., :2] - x[:1, :, :2], axis=-1)
    return dict(minimum_up_z=float(up.min()), terminal_up_z=float(up[-1].min()),
                maximum_horizontal_com_travel_m=float(travel.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-full-rollout', action='store_true',
                        help='Exit nonzero if a replay fails the authored check, ends early or interrupts the native domino cascade')
    args = parser.parse_args()
    with np.load(args.reference, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
        ref_x, ref_q = data['x'], data['q']
    ref_dt = metadata['dt']
    demo = metadata['official_demo']
    if (metadata['reference_final_check'] != 'PASS' or
            demo not in ('contacts.example_balance_bird', 'contacts.example_domino_spiral')):
        raise ValueError('Original accepted native rigid reference required')
    reference_seconds = (len(ref_x) - 1) * ref_dt
    reference_motion = describe(demo, ref_x, ref_q, ref_dt)
    results = []
    for path in args.recordings:
        run = json.loads(path.read_text())
        if run['demo'] != demo or run['newton_source']['revision'] != metadata['newton_sha']:
            raise ValueError('Reference and inference must use the same original asset')
        default_parameters = dict(contact_stiffness=None, contact_damping=None, friction=None)
        if run.get('applied_parameters',default_parameters) != metadata.get('applied_parameters',default_parameters):
            raise ValueError('Reference and inference must use the same contact parameters')
        with np.load(run['trajectory']['path'], allow_pickle=False) as model:
            x, q = model['x'], model['q']
        dt = run['dt']
        if x.shape[1:] != ref_x.shape[1:] or not np.allclose(x[0], ref_x[0], atol=1e-6, rtol=0):
            raise ValueError('Reference and inference must start from the same rigid poses')
        end_time = min((len(x) - 1) * dt, reference_seconds)
        times = np.arange(1 + int(round(end_time * 60))) / 60
        times = times[times <= end_time + 1e-9]
        first = np.rint(times / dt).astype(int)
        second = np.rint(times / ref_dt).astype(int)
        error = np.linalg.norm(x[first] - ref_x[second], axis=-1)
        quantized = min(first[-1] * dt, second[-1] * ref_dt)
        own = describe(demo, x[:first[-1] + 1], q[:first[-1] + 1], dt)
        native = describe(demo, ref_x[:second[-1] + 1], ref_q[:second[-1] + 1], ref_dt)
        gate_failures = []
        if run['test_final'] != 'PASS':
            gate_failures.append('authored_final_check')
        if end_time < reference_seconds - 1e-8:
            gate_failures.append('reference_duration')
        if (demo == 'contacts.example_domino_spiral' and
                own['contiguous_toppled'] < reference_motion['contiguous_toppled']):
            gate_failures.append('contiguous_domino_cascade')
        results.append(dict(recording=str(path), terminal_check=run['test_final'],
                            full_rollout_gate='FAIL' if gate_failures else 'PASS', gate_failures=gate_failures,
                            recorded_physical_seconds=run['physical_seconds'], common_physical_seconds=quantized,
                            frames_per_second=run['frames'] / run['seconds'], physical_substeps=run['physical_substeps'],
                            network_calls=run['network_calls']['shared'], vbd_calls=run['full_vbd_calls'],
                            analytic_predictor_rounds=sum(row['analytic_predictor_rounds'] for row in run['trace']),
                            repair_sweeps=sum(row['rigid_overlap_repair_sweeps'] for row in run['trace']),
                            trajectory_position_rms_m=float(np.sqrt(np.mean(error ** 2))),
                            model=own, native=native))
    result = dict(demo=demo, reference=str(args.reference), runs=results,
                  scope='Displayed positions at common 60 Hz endpoints. Toppling times measured on each saved substep grid.')
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if args.require_full_rollout and any(row['gate_failures'] for row in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
