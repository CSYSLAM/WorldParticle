"""Join completed history training, original tasks and runtime evidence.

An executed rollout, a strict source assertion and research acceptance are
separate fields. Missing evidence is an error, never an implied pass.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(a, b):
    with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
        return {key: float(np.max(np.abs(left[key] - right[key]))) for key in ('x', 'q', 'v', 'omega')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/shared_cycle_v10.json')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/shared_cycle_v10/shared_strict.pt')
    args = parser.parse_args()
    config = read(args.config)
    directory = ROOT / config['report_dir']
    training = read(directory / 'training.json')
    manifest = read(directory / 'data_manifest.json')
    selected = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    assert training['status'] == 'COMPLETED' and training['completed_updates'] > 0
    assert selected['step'] == training['selected_checkpoint_step'] > 0
    checkpoint_hash = digest(args.checkpoint)
    parent_path = ROOT / 'checkpoints/shared_official_transport_v8/shared_strict.pt'
    parent = torch.load(parent_path, map_location='cpu', weights_only=True)
    changed = {name: float((value - parent['model'][name]).abs().max())
               for name, value in selected['model'].items() if not torch.equal(value, parent['model'][name])}
    assert changed and all(name.startswith('response.entity_encoders.3.') for name in changed), changed
    counts = {}
    for row in manifest['scenes']:
        if row['split'] == 'train' and row.get('demo'):
            counts[row['demo']] = counts.get(row['demo'], 0) + training['sampled_training_updates'].get(row['dataset_id'], 0)
    native = read(directory / 'native/summary.json')
    live = read(directory / 'live_window.json')
    runtime = read(directory / 'trained_verification.json')
    modes = read(directory / 'mode_verification.json')
    heldout = read(directory / 'heldout_michell/evaluation.json')
    assert native['checkpoint_sha256'] == live['checkpoint_sha256'] == checkpoint_hash
    assert runtime['checkpoint_sha256'] == checkpoint_hash
    assert heldout['checkpoint_sha256'] == checkpoint_hash
    assert heldout['results'][0]['accepted']
    assert heldout['results'][0]['completed_substeps'] == heldout['results'][0]['requested_substeps']
    assert len(native['cases']) == 6 and all(row['completed'] for row in native['cases'])
    assert runtime['status'] == modes['status'] == 'PASS'
    assert live['failure'] is None and live['physical_substeps'] > 0
    assert live['full_vbd_calls'] == live['trajectory_files_read'] == 0
    regression = read(directory / 'legacy_regression/evaluation.json')['results'][0]
    old_error = difference(Path(regression['prediction_path']), ROOT / 'reports/coupling_v3/conditioned/evaluation/development_test_prediction.npz')
    assert all(value == 0 for value in old_error.values()), old_error
    trace = read(ROOT / 'reports/official_substeps/integrity.json')
    provenance_paths = list((ROOT / 'src/wp_vbd').glob('*.py')) + [args.config, ROOT / 'scripts/run_official_live.py']
    result = {
        'status': 'RESEARCH_PROGRESS_PARTIAL',
        'architecture': training['architecture'],
        'checkpoint_sha256': checkpoint_hash,
        'initialization_checkpoint_sha256': training['initialization_checkpoint_sha256'],
        'comparison_v8_checkpoint_sha256': digest(parent_path),
        'selected_stage_update': selected['step'],
        'completed_updates': training['completed_updates'],
        'learned_parameters': sum(value.numel() for value in selected['model'].values()),
        'stage_trainable_parameters': training['trainable_parameters'],
        'validation': {
            'initial_score': training['history'][0]['validation_score'],
            'selected_score': training['best_validation_score'],
            'steps_by_demo': config['training'].get('validation_steps_by_demo', {}),
            'cyclic_shape_spectrum': config['training'].get('validation_cyclic_shape', False),
            'scope': 'Predeclared v10 protocol; scores are not directly comparable to earlier stages',
        },
        'actual_training_demo_count': sum(value > 0 for value in counts.values()),
        'actual_training_updates_by_demo': counts,
        'same_checkpoint_all_native_cases': True,
        'changed_parameter_tensors_since_v8': changed,
        'all_other_v8_weights_bitwise_preserved': True,
        'old_four_official_demos': 'Inherited trained weights; no claim that all four full tasks were rerun with this release',
        'old_v4_240_step_difference': old_error,
        'runtime_verification': runtime['status'],
        'mode_verification': modes['status'],
        'heldout_michell': heldout['results'][0],
        'native': native,
        'quality_acceptance': False,
        'strict_final_check_failures': [row['demo'] for row in native['cases'] if row['test_final']!='PASS'],
        'live_window': live,
        'source_trace_integrity': {key: trace[key] for key in ('processed', 'integrity_pass')},
        'implementation_sha256': {str(path.relative_to(ROOT)): digest(path) for path in sorted(provenance_paths)},
        'all_51_demo_acceptance': False,
        'remaining_untrained_demos': 51 - sum(value > 0 for value in counts.values()),
        'known_limitations': [
            'General contacts, drives/limits, self-contact and multi-solver coupling remain unadmitted',
            'Physical realtime speed has not been reached',
            'Source default iteration budgets are not certified converged teachers',
            'Late Dahl local-force comparison exceeds its unchanged strict floating-point tolerance; diagnostic retained',
            'Measured geometry arithmetic bands permit small potential increases; no strict monotonicity claim',
        ],
    }
    (directory / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'checkpoint_sha256', 'completed_updates', 'actual_training_demo_count', 'remaining_untrained_demos', 'old_v4_240_step_difference')}, indent=2))


if __name__ == '__main__':
    main()
