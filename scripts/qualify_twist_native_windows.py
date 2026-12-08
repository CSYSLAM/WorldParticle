"""Audit every native state covered by selected official-twist training windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from audit_cloth_twist import crossings
from official_twist_dense import dense_sequences


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def measure(args):
    index, points, faces = args
    count, depth = crossings(points.astype(float), faces)
    return dict(index=index, crossing_count=count, maximum_crossing_depth_m=depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--recovery', action='store_true', help='Qualify a short, independently integrated own-state continuation')
    parser.add_argument('--native-strides', type=int, nargs='+',
                        help='Audit these exact native-step counts per student interval')
    parser.add_argument('--development-windows', type=int, default=1)
    parser.add_argument('--context-steps', type=int, default=2)
    parser.add_argument('--supervised-steps', type=int, default=3)
    parser.add_argument('--phases', type=int, choices=range(1, 9),
                        help='Audit the first authored phase windows used by a particular training run')
    args = parser.parse_args()
    if (min(args.workers, args.development_windows, args.supervised_steps) < 1 or args.context_steps < 0
            or (args.native_strides and min(args.native_strides) < 1)):
        parser.error('Worker, window, supervision and stride counts must be positive and context must be nonnegative')
    native = args.recording.resolve()
    tape = native.with_suffix('.npz')
    proof = json.loads(native.read_text())
    if (proof['status'] != 'PASS' or proof['original_rest_start_trajectory'] == args.recovery
            or not proof['template_static_unchanged']
            or proof['original_authored_final_check'] != 'PASS' or proof['initial_crossings']
            or proof['sha256'] != digest(tape) or (not args.recovery and proof['frames'] != 660)):
        raise ValueError('An immutable independent native recording with the declared start is required')

    source = json.loads(args.template.read_text())
    with np.load(tape) as data:
        metadata = json.loads(data['metadata'].item())
        faces = data['triangles']
        points = data['x'][:, :len(data['source__particle_q'])]
    if (metadata['official_demo'] != 'cloth.example_cloth_twist'
            or metadata['newton_sha'] != source['newton_sha']
            or len(points) != proof['native_steps'] + 1):
        raise ValueError('Recording scene, revision or observation count differs')
    if args.recovery and (not metadata.get('own_state_continuation')
                          or not metadata.get('initial_owned_state_sha256')
                          or not metadata.get('parent_model_recording_sha256')
                          or metadata['initial_physical_time_seconds'] != proof['source_initial_seconds']):
        raise ValueError('Recovery requires sealed learned-state provenance')

    template = source['scenes'][0]
    # These intervals include the first turn, the compressed middle,
    # and the shape after the clamps dwell. Each development block is
    # excluded from all training samples on the same native tape.
    intervals = ((720, 800), (1500, 1580), (2100, 2180), (2700, 2780),
                 (3300, 3380), (4320, 4400), (5380, 5460), (6520, 6600))
    if args.recovery:
        # Recovery blocks use the local timeline, leaving training examples
        # on both sides of the early and middle held-out observations.
        recovery_scale, remainder = divmod(proof['frames'], 60)
        if remainder or recovery_scale not in (1, 2):
            raise ValueError('Use a recovery tape of 60 or 120 display frames')
        intervals = tuple((lo * recovery_scale, hi * recovery_scale)
                          for lo, hi in ((105, 155), (280, 330), (505, 555)))
    refinement, remainder = divmod(proof['native_steps'], 10 * proof['frames'])
    if refinement < 1 or remainder:
        raise ValueError('Native recording does not cover an integer refinement of the authored clock')
    blocks = [dict(segment=0, phase_bin=phase, first=lo * refinement, last=hi * refinement)
              for phase, (lo, hi) in enumerate(intervals)]
    if args.phases is not None and args.phases > len(blocks):
        parser.error('Requested phase count exceeds the declared recording split')
    patterns = tuple(tuple(stride * refinement for stride in pattern) for pattern in ((10,), (5,), (3, 3, 4)))
    if args.native_strides:
        patterns = tuple((stride,) for stride in args.native_strides)
    iterations = proof['actual_vbd_iterations']
    plans = []
    for phase in range(args.phases or len(blocks)):
        start = 'recovery' if args.recovery else 'authored'
        row = dict(template, dataset_id=f'official_twist_{start}_native{iterations}_phase{phase}',
                   dense_phase=phase, path=str(tape), sha256=proof['sha256'],
                   teacher_iterations=iterations, reference_dt=metadata['dt'],
                   multirate=dict(reserved_development_blocks=blocks),
                   timeline_provenance=dict(template['timeline_provenance'],
                       teacher_iterations=iterations, teacher_states=len(points)))
        indices = {}
        for split, count in (('training', 3), ('development', args.development_windows)):
            windows = dense_sequences(row, split, args.context_steps, count, args.supervised_steps,
                                      patterns=patterns)
            indices[split] = sorted({index for window in windows for edge in window['transitions']
                                     for index in range(edge['index'], edge['index'] + edge['stride'] + 1)})
        if set(indices['training']).intersection(indices['development']):
            raise ValueError('Development states overlap training states')
        plans.append((row, indices))

    args.output.mkdir(parents=True, exist_ok=False)
    requested = sorted({index for _, groups in plans for indices in groups.values() for index in indices})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        features = {report['index']: report for report in pool.map(
            measure, ((index, points[index], faces) for index in requested))}
    qualified = []
    native_digest = digest(native)
    for row, indices in plans:
        checked = {split: [features[i] for i in indices[split]] for split in indices}
        maximum = max(item['maximum_crossing_depth_m'] for split in checked.values() for item in split)
        passed = maximum <= .00025
        report = dict(status='PASS' if passed else 'FAIL', path=str(tape), sha256=proof['sha256'],
                      native_run_report=str(native), native_run_report_sha256=native_digest,
                      maximum_crossing_depth_m=maximum, limit_m=.00025, checked_native_states=checked)
        evidence = args.output.resolve() / (row['dataset_id'] + '_quality.json')
        evidence.write_text(json.dumps(report, indent=2) + '\n')
        if passed:
            row.update(data_qualification=str(evidence), data_qualification_sha256=digest(evidence))
            qualified.append(row)
        print(row['dataset_id'], report['status'], maximum, flush=True)
    index = dict(newton_sha=source['newton_sha'], status='COMPLETE' if qualified else 'NO_QUALIFIED_WINDOWS',
                 native_run_report=str(native), native_run_report_sha256=native_digest,
                 phase_count=len(plans), checked_native_states=len(requested),
                 native_step_refinement=refinement, dense_step_strides=patterns,
                 context_steps=args.context_steps, supervised_steps=args.supervised_steps,
                 development_windows=args.development_windows, recovery=args.recovery, scenes=qualified)
    (args.output / 'manifest.json').write_text(json.dumps(index, indent=2) + '\n')


if __name__ == '__main__':
    main()
