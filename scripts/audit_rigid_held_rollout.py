"""Compare rigid model rollouts with same-asset native VBD states."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def upright(quaternions):
    q = quaternions / np.linalg.norm(quaternions, axis=-1, keepdims=True)
    return 1. - 2. * np.square(q[..., :2]).sum(-1)


def toppling(q, times):
    crossed = upright(q) < np.sqrt(.5)
    onset = [round(float(times[np.flatnonzero(column)[0]]), 6) if column.any() else None
             for column in crossed.T]
    reached = [i for i, value in enumerate(onset) if value is not None]
    leading_count = next((i for i, value in enumerate(onset) if value is None), len(onset))
    return dict(toppled=len(reached), contiguous_toppled=leading_count, first_45deg_seconds=onset)


def compare_toppling(model, reference):
    observed = model['first_45deg_seconds']
    expected = reference['first_45deg_seconds']
    delta = np.asarray([a - b for a, b in zip(observed, expected, strict=True)
                        if a is not None and b is not None])
    return {
        'paired_bodies': len(delta),
        'mean_lag_seconds': float(delta.mean()) if len(delta) else None,
        'rms_error_seconds': float(np.sqrt(np.mean(delta ** 2))) if len(delta) else None,
        'max_absolute_error_seconds': float(np.abs(delta).max()) if len(delta) else None,
        'last_body_lag_seconds': (observed[-1] - expected[-1]
                                  if observed[-1] is not None and expected[-1] is not None else None),
    }


def describe(demo, x, q, times):
    if demo == 'contacts.example_domino_spiral':
        return toppling(q, times)
    up = upright(q)
    travel = np.linalg.norm(x[..., :2] - x[:1, :, :2], axis=-1)
    return dict(minimum_up_z=float(up.min()), terminal_up_z=float(up[-1].min()),
                maximum_horizontal_com_travel_m=float(travel.max()))


def same_state_bytes(actual, expected):
    return (actual.shape == expected.shape and actual.dtype == expected.dtype
            and actual.tobytes() == expected.tobytes())


def nearest_samples(clock, queries):
    upper = np.searchsorted(clock, queries).clip(1, len(clock) - 1)
    lower = upper - 1
    return np.where(queries - clock[lower] < clock[upper] - queries, lower, upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-full-rollout', action='store_true',
                        help='Exit nonzero if a replay fails the authored check, ends early or interrupts the native domino cascade')
    parser.add_argument('--parity-baseline', type=Path,
                        help='Also require state equality to this independent model rollout at every saved substep')
    parser.add_argument('--require-inference-fps', type=float,
                        help='Require device-synchronized headless CUDA inference strictly above this FPS')
    args = parser.parse_args()
    if args.require_inference_fps is not None and (not math.isfinite(args.require_inference_fps)
                                                   or args.require_inference_fps <= 0):
        parser.error('Inference FPS threshold must be finite and positive')
    with np.load(args.reference, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
        ref_x, ref_q = data['x'], data['q']
    ref_dt = metadata['dt']
    demo = metadata['official_demo']
    if (metadata['reference_final_check'] != 'PASS' or
            demo not in ('contacts.example_balance_bird', 'contacts.example_domino_spiral')):
        raise ValueError('Original accepted native rigid reference required')
    reference_clock = np.arange(len(ref_x)) * ref_dt
    reference_seconds = reference_clock[-1]
    reference_motion = describe(demo, ref_x, ref_q, reference_clock)
    state_fields = ('x', 'q', 'v', 'omega')
    baseline = baseline_state = None
    if args.parity_baseline:
        baseline = json.loads(args.parity_baseline.read_text())
        if baseline['newton_source']['revision'] != metadata['newton_sha']:
            raise ValueError('The parity baseline needs the same Newton revision')
        with np.load(baseline['trajectory']['path'], allow_pickle=False) as tape:
            if 'physical_time' in tape:
                raise ValueError('Bitwise parity requires a fixed-step baseline')
            baseline_state = {field: tape[field] for field in state_fields}
    results = []
    for path in args.recordings:
        run = json.loads(path.read_text())
        if run['demo'] != demo or run['newton_source']['revision'] != metadata['newton_sha']:
            raise ValueError('Reference and inference must use the same original asset')
        default_parameters = dict(contact_stiffness=None, contact_damping=None, friction=None)
        if run.get('applied_parameters',default_parameters) != metadata.get('applied_parameters',default_parameters):
            raise ValueError('Reference and inference must use the same contact parameters')
        trajectory = run['trajectory']
        with Path(trajectory['path']).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != trajectory['sha256']:
                raise ValueError('Recorded rigid trajectory checksum mismatch')
        with np.load(trajectory['path'], allow_pickle=False) as model:
            x, q = model['x'], model['q']
            clock = model['physical_time'] if 'physical_time' in model else None
            display = model['frame_sample_indices'] if clock is not None else None
            parity = None
            if baseline_state is not None:
                matched = all(run.get(key) == baseline.get(key) for key in
                              ('demo', 'applied_parameters', 'dt', 'checkpoint_sha256',
                               'support_readout_checkpoint_sha256', 'rigid_tangent_readout_sha256',
                               'plane_readout_checkpoint_sha256'))
                if not matched:
                    raise ValueError('The parity baseline needs the same asset, material, step and weights')
                if clock is not None:
                    raise ValueError('Bitwise parity requires a fixed-step recording')
                parity = {field: same_state_bytes(model[field], baseline_state[field]) for field in state_fields}
        dt = run['dt']
        if x.shape[1:] != ref_x.shape[1:] or not np.allclose(x[0], ref_x[0], atol=1e-6, rtol=0):
            raise ValueError('Reference and inference must start from the same rigid poses')
        start_model = q[0] / np.linalg.norm(q[0], axis=-1, keepdims=True)
        start_native = ref_q[0] / np.linalg.norm(ref_q[0], axis=-1, keepdims=True)
        if not np.allclose(np.abs((start_model * start_native).sum(-1)), 1., atol=1e-10, rtol=0):
            raise ValueError('Reference and inference must start from the same rigid orientations')
        variable_step = clock is not None
        if variable_step:
            if (clock.shape != (len(x),) or clock[0] != 0. or not np.isfinite(clock).all()
                    or not (np.diff(clock) > 0.).all() or not np.isclose(clock[-1], run['physical_seconds'])
                    or display.shape != (run['frames'] + 1,) or not np.issubdtype(display.dtype, np.integer)
                    or display[0] != 0 or (display >= len(x)).any() or not (np.diff(display) > 0).all()
                    or not np.allclose(clock[display], np.arange(len(display)) / 60, rtol=0., atol=1e-9)):
                raise ValueError('Invalid rigid substep clock or display samples')
        else:
            clock = np.arange(len(x)) * dt
        end_time = min(clock[-1], reference_seconds)
        times = np.arange(1 + int(round(end_time * 60))) / 60
        times = times[times <= end_time + 1e-9]
        first = nearest_samples(clock, times) if variable_step else np.rint(times / dt).astype(int)
        second = np.rint(times / ref_dt).astype(int)
        error = np.linalg.norm(x[first] - ref_x[second], axis=-1)
        model_terminal = q[first[-1]]
        reference_terminal = ref_q[second[-1]]
        cosine = (model_terminal * reference_terminal).sum(-1) / (
            np.linalg.norm(model_terminal, axis=-1) * np.linalg.norm(reference_terminal, axis=-1))
        terminal_angles = 2. * np.arccos(np.clip(np.abs(cosine), 0., 1.))
        quantized = min(clock[first[-1]], reference_clock[second[-1]])
        own = describe(demo, x[:first[-1] + 1], q[:first[-1] + 1], clock[:first[-1] + 1])
        native = describe(demo, ref_x[:second[-1] + 1], ref_q[:second[-1] + 1], reference_clock[:second[-1] + 1])
        gate_failures = []
        if run['test_final'] != 'PASS':
            gate_failures.append('authored_final_check')
        if end_time < reference_seconds - 1e-8:
            gate_failures.append('reference_duration')
        if (demo == 'contacts.example_domino_spiral' and
                own['contiguous_toppled'] < reference_motion['contiguous_toppled']):
            gate_failures.append('contiguous_domino_cascade')
        if parity is not None and not all(parity.values()):
            gate_failures.append('model_state_parity')
        timing = run.get('frame_timing', {})
        fps = timing.get('headless_inference_fps')
        fps_pass = None
        if args.require_inference_fps is not None:
            fps_pass = (str(timing.get('device', '')).startswith('cuda')
                        and timing.get('synchronization') == 'cuda_device_at_frame_completion'
                        and timing.get('frames_timed') == run['frames'] > 0
                        and fps is not None and math.isfinite(fps) and fps > args.require_inference_fps)
        separation = [(index + 1, row['minimum_separation']) for index, row in enumerate(run['trace'])
                      if row.get('minimum_separation') is not None]
        worst_index, worst_separation = min(separation, key=lambda sample: sample[1]) if separation else (None, None)
        overlap = max(0., -worst_separation) if worst_separation is not None else None
        overlap_time = (float(clock[worst_index]) if overlap and len(run['trace']) == len(clock) - 1 else None)
        results.append(dict(recording=str(path), terminal_check=run['test_final'],
                            full_rollout_gate='FAIL' if gate_failures else 'PASS', gate_failures=gate_failures,
                            recorded_physical_seconds=run['physical_seconds'], common_physical_seconds=quantized,
                            frames_per_second=run['frames'] / run['seconds'], physical_substeps=run['physical_substeps'],
                            headless_inference_fps=fps, required_inference_fps=args.require_inference_fps,
                            inference_fps_pass=fps_pass,
                            live_render_fps=timing.get('live_render_fps'),
                            model_state_bitwise=parity,
                            maximum_physical_overlap_m=overlap, maximum_physical_overlap_time_s=overlap_time,
                            network_calls=run['network_calls']['shared'], vbd_calls=run['full_vbd_calls'],
                            analytic_predictor_rounds=sum(row['analytic_predictor_rounds'] for row in run['trace']),
                            repair_sweeps=sum(row['rigid_overlap_repair_sweeps'] for row in run['trace']),
                            trajectory_position_rms_m=float(np.sqrt(np.mean(error ** 2))),
                            terminal_position_rms_m=float(np.sqrt(np.mean(error[-1] ** 2))),
                            terminal_orientation_rms_degrees=float(np.sqrt(np.mean(np.rad2deg(terminal_angles) ** 2))),
                            model=own, native=native,
                            toppling_timing=compare_toppling(own, native)
                            if demo == 'contacts.example_domino_spiral' else None))
    result = dict(demo=demo, reference=str(args.reference), runs=results,
                  parity_baseline=str(args.parity_baseline) if args.parity_baseline else None,
                  scope='Displayed positions at common 60 Hz endpoints. Toppling times measured on each saved substep grid.')
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if (args.require_full_rollout or args.parity_baseline) and any(row['gate_failures'] for row in results):
        raise SystemExit(1)
    if args.require_inference_fps is not None and any(not row['inference_fps_pass'] for row in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
