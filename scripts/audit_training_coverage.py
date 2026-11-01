"""Derive all-demo progress from datasets and actual sampling counts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wp_vbd.reference_tape import TRACE_FEATURE_SET


def audit(training_path=None,output_prefix=None):
    inventory = json.loads((ROOT / 'reports/official_demos/coverage.json').read_text())
    cycle=ROOT/'reports/rod_cycle_v10/training.json'
    newest=cycle if cycle.exists() else ROOT/'reports/rod_history_v9/training.json'
    training_path=training_path or (newest if newest.exists() else ROOT/'reports/official_demos/transport/training.json')
    training_path=training_path.resolve()
    training = json.loads(training_path.read_text())
    manifest = json.loads((training_path.parent/'data_manifest.json').read_text())
    updates = training.get('selected_checkpoint_sampled_updates',training['sampled_training_updates'])
    architecture=training.get('architecture','legacy_shared')
    needs_requalification=architecture in ('shared_protected_v17','shared_inverse_v18','shared_vector_v19','shared_hierarchy_v20')
    checkpoint=ROOT/training.get('config',{}).get('checkpoint_dir','checkpoints/unavailable')/'shared_strict.pt'
    checkpoint_digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.exists() else None
    sampled = {}
    for row in manifest['scenes']:
        if row['split'] == 'train' and row.get('demo'):
            sampled[row['demo']] = sampled.get(row['demo'], 0) + updates.get(row.get('dataset_id', str(row['index'])), 0)
    rows = []
    for example in inventory['examples']:
        identifier = example['id']
        trace_path = ROOT / 'reports/official_substeps/full' / (identifier + '.json')
        trace = json.loads(trace_path.read_text()) if trace_path.exists() else {}
        row = {'id': identifier, 'reference_execution': example.get('reference_execution_status', 'NOT_RUN'), 'substep_trace': trace.get('status', 'NOT_RUN'), 'trace_feature_set': trace.get('trace_feature_set', 0), 'trace_frames': trace.get('frames_completed', 0), 'trace_vbd_calls': trace.get('physical_vbd_calls', 0), 'actual_sampled_training_updates': sampled.get(identifier, 0), 'trained': sampled.get(identifier, 0) > 0, 'inference_acceptance': example['acceptance_status'], 'pending_operators': example['missing_operators']}
        rows.append(row)
        if needs_requalification:
            # Old-network acceptance cannot be inherited by a new active NN.
            row['inference_acceptance']='NOT_REQUALIFIED_FOR_THIS_ARCHITECTURE'
            native=training_path.parent/'native'/(identifier+'.json')
            if native.exists():
                result=json.loads(native.read_text())
                if checkpoint_digest and result.get('checkpoint_sha256')==checkpoint_digest:
                    row['inference_acceptance']='ORIGINAL_TERMINAL_PASS_ONLY' if result.get('test_final')=='PASS' else 'FAIL'
        row['teacher_certification']=example.get('teacher_certification','NOT_CERTIFIED')
    report = {'candidate_count': len(rows), 'substep_trace_ready': sum(row['substep_trace'] == 'PHYSICAL_SUBSTEP_TRACE_READY' for row in rows), 'substep_trace_current_format_ready': sum(row['substep_trace'] == 'PHYSICAL_SUBSTEP_TRACE_READY' and row['trace_feature_set'] == TRACE_FEATURE_SET for row in rows), 'required_trace_feature_set': TRACE_FEATURE_SET, 'actually_sampled_in_shared_training': sum(row['trained'] for row in rows), 'not_yet_trained': sum(not row['trained'] for row in rows), 'all_trained': all(row['trained'] for row in rows), 'all_inference_accepted': all(row['inference_acceptance'] == 'PASS' for row in rows), 'scope': 'A substep trace is data preparation only; the trained column requires actual optimizer sampling counts. Original terminal checks do not imply visual, accuracy or speed acceptance.', 'examples': rows}
    report['training_report']=str(training_path.relative_to(ROOT))
    report['training_architecture']=architecture
    report['optimizer_count_scope']='selected_checkpoint_sampled_updates' if 'selected_checkpoint_sampled_updates' in training else 'completed_run_samples; selected-weight subset was not separately recorded'
    report['historical_neural_coverage_inherited']=not needs_requalification
    if needs_requalification:
        report['historical_original_demo_training_count']=manifest.get('historical_original_demo_training_count')
        report['scope']+=' New active neural architecture: old NN coverage/acceptance is not inherited; original terminal PASS alone remains separate from full inference acceptance.'
    report['training_status']=training['status']
    report['selected_checkpoint_step']=training.get('selected_checkpoint_step')
    report['full_episode_converged_teacher_count']=sum(row['teacher_certification']=='FULL_EPISODE_CERTIFIED' for row in rows)
    report['training_teacher_scope']=training.get('config',{}).get('scope',{}).get('teacher_target','Original authored budgets; convergence certification is separate')
    prefix=output_prefix or ROOT/'reports/all_demo_training_progress'
    output=Path(str(prefix)+'.json');output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    with Path(str(prefix)+'.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'pending_operators': ';'.join(row['pending_operators'])})
    print(json.dumps({key: value for key, value in report.items() if key != 'examples'}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-trained', action='store_true')
    parser.add_argument('--training-report',type=Path)
    parser.add_argument('--output-prefix',type=Path,help='Separate architecture audit without overwriting the historical default report')
    args = parser.parse_args()
    result = audit(args.training_report,args.output_prefix)
    raise SystemExit(1 if args.require_trained and not result['all_trained'] else 0)
