"""Replay unseen W1 grasp configurations using a fixed residual checkpoint."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from audit_w1_dual_grasp import grasp_deltas
from train_residual_optimizer import ROOT, digest, write_json


def configuration(values):
    return {key: values.get(key, default) for key, default in (
        ('style', 'side'), ('objects', 'cylinder_ball'), ('release', False),
        ('friction', 2.5), ('soft_lambda', 500000.), ('rigid_size_scale', 1.),
        ('soft_size_scale', [1., 1., 1.]))}


def read_json(path):
    return json.loads(path.read_text())


def model_selection_references(contract):
    selected = set().union(*contract['selected'].values())
    references = {}
    for name, sha in contract['manifests'].items():
        manifest = Path(name)
        if digest(manifest) != sha:
            raise ValueError(f'Model selection manifest changed: {manifest}')
        for row in read_json(manifest)['scenes']:
            dataset = row['dataset_id']
            if row['loader'] != 'w1_dual_vbd_tape' or dataset not in selected:
                continue
            proof = Path(row['path'])
            if digest(proof) != row['sha256']:
                raise ValueError(f'Dataset recording proof changed: {proof}')
            recording = Path(read_json(proof)['recording'])
            run = read_json(recording / 'run.json')
            references[dataset] = dict(configuration=configuration(run['physical_parameters']),
                                       trajectory_sha256=digest(recording / 'trajectory.npz'))
    if not references:
        raise ValueError('The checkpoint must identify its W1 dual-grasp model selection data')
    return references


def review_case(case, source, destination, checkpoint, checkpoint_sha, known, rigid_friction_history):
    native = (source / case['native_recording']).resolve()
    reference_run = native / 'run.json'
    native_sha = digest(native / 'trajectory.npz')
    reference = read_json(reference_run)
    spec = configuration(reference['physical_parameters'])
    unseen = all(spec != entry['configuration'] and native_sha != entry['trajectory_sha256']
                 for entry in known.values())
    result = dict(configuration=spec, native_recording=str(native),
                  native_trajectory_sha256=native_sha, configuration_unseen=unseen)
    if (native_sha != case['trajectory_sha256'] or digest(reference_run) != case['run_sha256']
            or reference['mode'] != 'continuous_pure_vbd_teacher' or reference['status'] != 'COMPLETE'
            or not reference['native_task_audit']['accepted'] or not unseen):
        return dict(result, status='REFERENCE_REQUIRES_REVIEW')

    model = destination / 'model'
    attempt = 1
    while model.exists():
        run_file = model / 'run.json'
        if run_file.is_file() and (model / 'trajectory.npz').is_file():
            candidate = read_json(run_file)
            if (candidate['status'] == 'COMPLETE' and candidate['checkpoint_sha256'] == checkpoint_sha
                    and candidate['substeps'] == case['solver_substeps']
                    and candidate.get('persistent_rigid_friction', False) == rigid_friction_history
                    and candidate['execution_policy'] == 'reference' and candidate['residual_constraint_coarse']):
                break
        attempt += 1
        model = destination / f'model_attempt_{attempt}'
    else:
        command = [sys.executable, '-u', str(ROOT / 'scripts/run_w1_dual_grasp.py'),
                   '--checkpoint', str(checkpoint), '--asset', reference['asset'], '--device', 'cpu',
                   '--execution-policy', 'reference', '--output', str(model), '--residual-constraint-coarse',
                   '--substeps', str(case['solver_substeps']), '--motion-budget', '.012',
                   '--style', spec['style'], '--objects', spec['objects'], '--friction', str(spec['friction']),
                   '--soft-lambda', str(spec['soft_lambda']), '--rigid-size-scale', str(spec['rigid_size_scale']),
                   '--soft-size-scale', *map(str, spec['soft_size_scale'])]
        command.append('--persistent-rigid-friction' if rigid_friction_history else '--no-persistent-rigid-friction')
        if spec['release']:
            command.append('--release')
        with (destination / 'inference.log').open('a') as log:
            code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        result.update(inference_command=command, inference_exit_code=code)
        if code:
            return dict(result, model_recording=str(model), status='EXECUTION_INCOMPLETE')

    candidate = read_json(model / 'run.json')
    result.update(model_recording=str(model), model_frames=candidate['frames_completed'])
    if candidate['status'] != 'COMPLETE' or candidate['checkpoint_sha256'] != checkpoint_sha:
        return dict(result, status='EXECUTION_INCOMPLETE')
    quality = destination / 'quality.json'
    with TemporaryDirectory(dir=destination) as work, (destination / 'audit.log').open('a') as log:
        measured = Path(work) / 'quality.json'
        result['audit_exit_code'] = subprocess.run(
            [sys.executable, '-u', str(ROOT / 'scripts/audit_w1_dual_grasp.py'),
             '--recording', str(model), '--reference', str(native),
             '--report', str(measured), '--qualify-hold'],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        if not measured.is_file():
            return dict(result, status='AUDIT_REQUIRES_REVIEW')
        measured.replace(quality)
    audit = read_json(quality)
    return dict(result, status=audit['status'], audit=str(quality), **grasp_deltas(audit['model'], audit['reference']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--persistent-rigid-friction', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    checkpoint = args.checkpoint.resolve()
    checkpoint_sha = digest(checkpoint)
    weights = torch.load(checkpoint, weights_only=True, map_location='cpu')
    contract = weights['contract']
    history = (bool(weights['model_config'].get('persistent_rigid_friction'))
               if args.persistent_rigid_friction is None else args.persistent_rigid_friction)
    known = model_selection_references(contract)
    cases = read_json(manifest)['cases']
    if (not cases or any(name in ('.', '..') or Path(name).name != name or case['solver_substeps'] < 1
                         for name, case in cases.items())):
        raise ValueError('A manifest must provide named active grasps with a positive solver cadence')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status='RUNNING', checkpoint_sha256=checkpoint_sha,
                  reference_manifest_sha256=digest(manifest), model_selection_references=known,
                  persistent_rigid_friction=history,
                  scope='Authored grasp task acceptance with separately reported model-minus-native geometry and motion deltas.',
                  results={}, pending=list(cases))
    write_json(output / 'manifest.json', report)
    for name, case in cases.items():
        destination = output / name
        destination.mkdir(exist_ok=True)
        report['results'][name] = review_case(case, manifest.parent, destination, checkpoint, checkpoint_sha, known, history)
        report['pending'].remove(name)
        write_json(output / 'manifest.json', report)
    report['status'] = 'PASS' if all(result['status'] == 'PASS' for result in report['results'].values()) else 'REQUIRES_REVIEW'
    write_json(output / 'manifest.json', report)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
