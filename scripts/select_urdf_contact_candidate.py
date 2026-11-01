"""Freeze an eligible trial prefix that actually samples URDF ground contact.

The original minimum-development-score selection remains immutable. This
separate initial-demo candidate requires source contact input and a real
gradient at a selected URDF sample, retaining every original object cap.
"""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    import numpy as np
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import load_sample, select, controlled_start, external_inputs
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    trial_dir = ROOT / 'reports/shared_urdf_v32'
    training = json.loads((trial_dir / 'training.json').read_text()); manifest = json.loads((trial_dir / 'data_manifest.json').read_text())
    assert training['status'] == 'TRAINING_COMPLETED' and training['completed_updates'] == 96
    optimizer_epsilon = inspect.signature(torch.optim.AdamW).parameters['eps'].default
    tape = ROOT / '.local/packed_world_v32/reference/basic.example_basic_urdf'
    tape_manifest = json.loads((tape / 'manifest.json').read_text())
    def contact_count(index):
        offset = 0
        for chunk in tape_manifest['chunks']:
            if index < offset + chunk['steps']:
                path = tape / chunk['path']; assert sha(path) == chunk['sha256']
                with np.load(path, allow_pickle=False) as archive:
                    record = json.loads(str(archive['records']))[index - offset]
                    assert record['metadata']['sequence'] == index
                    return int(archive[record['fields']['contacts_before__rigid_contact_count']][0])
            offset += chunk['steps']
        raise IndexError(index)
    urdf_samples = [{**sample, 'source_contact_count': contact_count(sample['index'])} for sample in training['optimization_samples'] if sample['dataset'] == 'urdf_train_default']
    eligible = []
    for record in training['history']:
        samples = [sample for sample in urdf_samples if sample['update'] <= record['update'] and sample['source_contact_count'] > 0 and sample['gradient_norm'] > optimizer_epsilon]
        if record['eligible'] and samples: eligible.append((record, samples))
    assert eligible, 'No eligible prefix sampled a URDF contact input with a real gradient'
    record, contact_samples = min(eligible, key=lambda value: value[0]['score'])
    assert record['update'] == training['completed_updates'], 'Archive intermediate source weights explicitly before selecting that prefix'
    source = ROOT / 'checkpoints/shared_urdf_v32/last.pt'
    chosen = torch.load(source, weights_only=True, map_location='cpu')
    assert chosen['step'] == record['update']
    reference = training['reference_validation']
    assert all(value <= reference[key] + .05 * max(reference[key], 1e-4) for key, value in record['metrics'].items())
    parent_dir = ROOT / 'reports/shared_prescribed_v30'; parent_path = ROOT / 'checkpoints/shared_prescribed_v30/shared_strict.pt'
    parent = json.loads((parent_dir / 'checkpoint.json').read_text()); before = torch.load(parent_path, weights_only=True, map_location='cpu')
    assert sha(parent_path) == chosen['parent_checkpoint_sha256'] == parent['checkpoint_sha256']
    prefix = 'protected_response.coarse_response.'
    assert chosen['model'].keys() == before['model'].keys()
    assert all(torch.equal(value, chosen['model'][name]) for name, value in before['model'].items() if not name.startswith(prefix))
    change = sum(float((chosen['model'][name].double() - value.double()).square().sum()) for name, value in before['model'].items() if name.startswith(prefix))**.5
    assert change > 0
    samples = [sample for sample in training['optimization_samples'] if sample['update'] <= chosen['step']]
    counts = chosen['sampled_updates']; assert sum(counts.values()) == len(samples) == 96
    for key, amount in counts.items(): assert sum(sample['dataset'] == key for sample in samples) == amount > 0
    nonzero = {key: sum(sample['dataset'] == key and sample['gradient_norm'] > 0 for sample in samples) for key in counts}
    assert all(nonzero.values())
    model = MixedSolver(chosen['config']['model']).eval(); model.load_state_dict(chosen['model'])
    original = MixedSolver(before['config']['model']).eval(); original.load_state_dict(before['model'])
    assert sum(p.numel() for p in model.protected_response.parameters()) == 84139
    affected = {row['demo'] for row in manifest['current_optimization_scenes']}
    legacy_manifest = json.loads((ROOT / 'reports/shared_legacy_suite_v25/data_manifest.json').read_text())
    audited = []
    for demo in sorted(set(parent['trained_official_demos']) - affected):
        row = next(row for row in legacy_manifest['scenes'] if row.get('demo') == demo and row['split'] in ('train', 'train_temporal_prefix_and_validation_suffix'))
        path = ROOT / row['path']; assert sha(path) == row['sha256']
        scene, states = load_sample(path, 'cpu')
        index = int(scene.qualified_starts[0]) if scene.metadata.get('data_layout') == 'teacher_queried_windows_v1' else min(100, len(states['x']) - 2)
        current = controlled_start(scene, select(states, slice(index, index + 1)), states, index)
        assert not bool((scene.layout.relation_kind >= 7).any()) and scene.metadata['contract'] != 'rigid_joint_contact_finite_v26'
        with torch.no_grad():
            a, ad = original(scene, current, scene.metadata['dt'], **external_inputs(states, slice(index, index + 1)))
            b, bd = model(scene, current, scene.metadata['dt'], **external_inputs(states, slice(index, index + 1)))
        assert bool(ad['accepted'].all() & bd['accepted'].all())
        assert all(torch.equal(getattr(a, key), getattr(b, key)) for key in ('x', 'q', 'v', 'omega'))
        assert all(torch.equal(value, b.history[key]) for key, value in (a.history or {}).items())
        audited.append({'demo': demo, 'dataset': row.get('dataset_id') or row['path'], 'state_and_history_bitexact': True})
    assert len(audited) == 10
    lineage = {row['dataset']: copy.deepcopy(row) for row in parent['selected_checkpoint_datasets']}
    for row in manifest['current_optimization_scenes']:
        key = row['dataset_id']; old = lineage.get(key, {'dataset': key, 'official_demo': row['demo'], 'updates': 0})
        lineage[key] = {**old, 'ancestor_selected_updates': old['updates'], 'current_selected_updates': counts[key], 'updates': old['updates'] + counts[key]}
    demos = sorted({row['official_demo'] for row in lineage.values() if row['official_demo']})
    assert len(demos) == 20 and sum(row['updates'] for row in lineage.values()) == 624
    directory = ROOT / 'reports/shared_urdf_contact_v32'; target = ROOT / 'checkpoints/shared_urdf_contact_v32/shared_coverage.pt'
    if target.exists() or (directory / 'checkpoint.json').exists(): raise FileExistsError('Contact-coverage candidates are immutable')
    directory.mkdir(parents=True, exist_ok=True); target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(source.read_bytes())
    result = {'status': 'CONTACT_COVERED_CANDIDATE_FROZEN_FOR_NATIVE_TASKS', 'checkpoint': str(target.relative_to(ROOT)), 'checkpoint_sha256': sha(target), 'parent_checkpoint_sha256': parent['checkpoint_sha256'], 'selected_new_updates': 96, 'completed_current_trial_updates': 96, 'selection_freeze_additional_optimizer_updates': 0, 'source_trial': str(trial_dir.relative_to(ROOT)), 'source_trial_report_sha256': sha(trial_dir / 'training.json'), 'source_data_manifest_sha256': sha(trial_dir / 'data_manifest.json'), 'original_trial_selected_step': training['selected_step'], 'selection': 'Separate initial-demo selection: require source contact input and selected URDF gradient above Adam epsilon, then minimize development score among prefixes within unchanged per-object 5% caps and 1e-4 loss floor. Original minimum-score selection remains untouched. Source contact count records candidates, not a force on every row.', 'gradient_floor_for_phase_coverage': optimizer_epsilon, 'selected_contact_samples': contact_samples, 'all_urdf_trial_samples': urdf_samples, 'candidate_relative_validation_score': record['score'], 'all_object_validation_caps_passed': True, 'trained_official_demo_count': len(demos), 'trained_official_demos': demos, 'current_stage_optimizer_datasets': counts, 'current_stage_nonzero_gradient_updates': nonzero, 'selected_checkpoint_datasets': list(lineage.values()), 'count_scope': '528 actual selected ancestor samples plus 96 actual samples from this selected source-trial prefix. Selection/copy adds zero optimization. Training coverage and full native acceptance remain independent.', 'inherited_legacy_behavior_audit': audited, 'frozen_active_parameters_bitexact': True, 'active_neural_parameters': 84139, 'shared_head_parameter_change_norm': change, 'full_vbd_prediction_calls': 0, 'scope': 'Real selected training coverage is 20/51. Full original 100-world native task, all remaining 31 demos and realtime are not established by this candidate freeze.'}
    (directory / 'checkpoint.json').write_text(json.dumps(result, indent=2) + '\n')
    (directory / 'weight_ancestry_audit.json').write_text(json.dumps({'status': 'SELECTED_CONTACT_PREFIX_AND_ACTIVE_WEIGHT_ANCESTRY_VERIFIED', 'checkpoint_sha256': result['checkpoint_sha256'], 'selected_ancestor_and_current_samples': 624, 'cumulative_active_trained_official_demos': 20, 'current_selected_optimizer_updates': 96, 'shared_head_parameter_change_norm': change, 'all_other_model_tensors_bitexact': True, 'inherited_legacy_actual_prediction_count': 10, 'selected_source_contact_samples': contact_samples, 'source_trial_report_sha256': result['source_trial_report_sha256'], 'full_vbd_prediction_calls': 0}, indent=2) + '\n')
    (directory / '.gitignore').write_text('*.npz\n*.log\n'); (trial_dir / '.gitignore').write_text('*.npz\n*.log\n')
    print(json.dumps({key: result[key] for key in ('status', 'checkpoint_sha256', 'trained_official_demo_count', 'selected_new_updates', 'selected_contact_samples')}, indent=2))


if __name__ == '__main__':
    main()
