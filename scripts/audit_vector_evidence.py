"""Cross-check frozen v19 weights, report fingerprints and partial acceptance."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

import torch

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'reports/shared_vector_v19'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((DIRECTORY / (name + '.json')).read_text())


def main():
    checkpoint = ROOT / 'checkpoints/shared_vector_v19/shared_strict.pt'
    selected_digest = digest(checkpoint)
    assert selected_digest == 'f68d3ca36602c91c777cf81b65be4d61a906c0817cfcf84d99d0c9a48b7536b4'
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    training = read('training')
    candidate = read('candidate')
    assert stored['step'] == candidate['selected_update'] == training['selected_checkpoint_step'] == 64
    assert training['status'] == 'COMPLETED' and training['completed_updates'] == 128
    assert sum(training['sampled_training_updates'].values()) == 128
    assert len(training['sampled_training_updates']) == 18 and min(training['sampled_training_updates'].values()) > 0
    assert training['trainable_parameters'] == 8295
    assert training['training_source_static_values_preserved'] and training['frozen_parameters_preserved']
    history = {row['step']: row for row in training['history']}
    assert history[64]['validation']['selection']['eligible']
    assert not history[128]['validation']['selection']['eligible']
    assert not candidate['default_promoted']

    # Initialization, the raw training save and old-model regression intentionally
    # use different files. Check each against its own immutable evidence source.
    probe_digest = digest(ROOT / 'checkpoints/shared_vector_v19/architecture_probe.pt')
    expected = {name: probe_digest for name in ('initialization', 'verification', 'runtime_initial')}
    expected['training'] = digest(ROOT / 'checkpoints/shared_vector_v19/shared.pt')
    expected['legacy_regression'] = digest(ROOT / 'checkpoints/mixed_conditioned_v4/shared.pt')
    checked = 0
    for path in DIRECTORY.rglob('*.json'):
        if path.relative_to(DIRECTORY).parts[0] == 'attempts':
            continue
        report = json.loads(path.read_text())
        implementation = report.get('implementation_sha256', {})
        if isinstance(implementation, str):
            assert path.stem == 'anchored_factor_probe'
            implementation = {'anchored_subspace.py': implementation}
        for name, value in implementation.items():
            assert digest(ROOT / 'src/wp_vbd' / name) == value, (str(path), name)
            checked += 1
        if 'checkpoint_sha256' in report:
            assert report['checkpoint_sha256'] == expected.get(path.stem, selected_digest), str(path)

    for name in ('operator_verification', 'runtime_initial', 'runtime_trained', 'legacy_regression'):
        assert read(name)['status'] == 'PASS'
    for group in ('mixed', 'validation_full', 'fresh133'):
        for mode in ('physical', 'physical_vector', 'learned'):
            report = read(group + '_' + mode + '/evaluation')
            assert report['learning_enabled'] == (mode == 'learned') and report['newton_import_blocked']
            for row in report['results']:
                assert row['accepted'] and row['completed_substeps'] == row['requested_substeps']
                assert row['future_teacher_poison_error'] == 0
    native = read('native/summary')
    assert native['original_final_checks_passed'] == 3
    assert all(row['test_final'] == 'PASS' and row['completed'] and
               row['full_vbd_calls'] == 0 and row['trajectory_files_read'] == 0 for row in native['cases'])
    control = read('michell_physical_vector')
    assert control['status'] == 'FAIL' and control['physical_substeps'] == 2880 and control['failure'] is None
    assert control['response_mode'] == 'physical_vector' and not control['learning_enabled']
    assert control['active_neural_parameters'] == 0
    live = read('mixed_live')
    assert live['frames'] == 240 and live['status'] == 'LIVE_INFERENCE_EXECUTED'
    assert live['trajectory_files_read'] == 0 and live['teacher_constructor_and_step'] == 'FORBIDDEN'
    coverage = read('training_coverage')
    assert coverage['actually_sampled_in_shared_training'] == 1 and coverage['candidate_count'] == 51
    assert not coverage['all_trained'] and not coverage['all_inference_accepted']
    assert sum(row['inference_acceptance'] == 'ORIGINAL_TERMINAL_PASS_ONLY' for row in coverage['examples']) == 3
    assert expected['legacy_regression'] == '5c618135c1039dfb00d809f2e6642af393a343dbccca1a8e809a2522e7de41bb'
    assert digest(ROOT / 'checkpoints/shared_cycle_v10/shared_strict.pt') == 'a939ad81162f9fa8094568beff8166cbbd15e40d78f78266d5ac1d3cbd7bf64c'
    newton = Path('/home/oem/code/engine/newton')
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=newton, text=True).strip() == '25298aea1691e060c86f95e8d2b773c898c006d3'
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=newton, text=True).strip()
    changed = subprocess.check_output(['git', 'ls-files', '-m', '-o', '--exclude-standard'], cwd=ROOT, text=True).splitlines()
    for name in changed:
        if name.endswith('.py'):
            ast.parse((ROOT / name).read_text())
    report = {'status': 'FINAL_CROSS_REPORT_AUDIT_PASS', 'checkpoint_sha256': selected_digest,
              'implementation_hash_checks': checked, 'selected_update': 64, 'completed_updates': 128,
              'native_original_checks': 3, 'official_training_coverage': '1/51',
              'physical_vector_closed_ring_failure_preserved': True,
              'default_weights_and_newton_preserved': True,
              'scope': 'Report and provenance consistency, not all-demo quality acceptance.'}
    (DIRECTORY / 'evidence_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
