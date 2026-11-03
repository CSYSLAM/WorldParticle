"""Verify actual legacy development coverage and explicit new parameter cases."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.development_cases import validation_rows,case_key,comparison_metric,equal_dataset_score,verify_case_metrics
    from wp_vbd.development_baseline import recorded_policies,extend_policies
    old_source=subprocess.check_output(['git','show','da8baee:src/wp_vbd/development_baseline.py'],cwd=ROOT,text=True)
    old={};exec(compile(old_source,'git:da8baee:development_baseline.py','exec'),old)
    manifest=json.loads((ROOT/'reports/shared_normal_648_v211/data_manifest.json').read_text());rows=manifest['scenes']
    expected=[];seen=set()
    for row in rows:
        key=row.get('demo') or 'coupled_replay'
        if key not in seen:seen.add(key);expected.append(row)
    assert validation_rows(rows)==expected
    producer=json.loads((ROOT/'reports/shared_normal_648_v211/training.json').read_text())
    for selected in producer['validation_history']:
        metrics=selected['metrics']
        assert recorded_policies(metrics,producer['development_comparison_policy'])==old['recorded_policies'](metrics,producer['development_comparison_policy'])
        previous=sum(sum(1+(o['new648']-o['old32'])/max(o['old32'],.1) for o in r['objects'])/len(r['objects']) for r in metrics)/len(metrics)
        assert equal_dataset_score(metrics).hex()==previous.hex()
    stopped=json.loads((ROOT/'reports/shared_normal_648_v161/training.json').read_text())
    stopped_rows=json.loads((ROOT/'reports/shared_normal_648_v161/data_manifest.json').read_text())['scenes']
    assert extend_policies(stopped,stopped_rows,stopped['config'])==old['extend_policies'](stopped,stopped_rows,stopped['config'])
    candidates=json.loads((ROOT/'reports/native_asset_training_v254/next_course_candidates.json').read_text())['candidate_rows']
    candidates=[{**r,'development_windows':r['validation_starts']} for r in candidates]
    expanded=validation_rows([*rows,*candidates]);added=expanded[len(expected):]
    assert len(added)==4 and len({case_key(r) for r in added})==4
    assert [r['validation_starts'][0] for r in added]==[900,2800,900,2800]
    assert len({r['dataset_id'] for r in added})==2
    checks={'actual_legacy_first_per_demo_order_and_rows_identical':True,
        'actual_legacy_comparison_policies_and_selection_scores_bitexact':True,
        'actual_stopped_parent_extension_policies_unchanged':True,
        'two_actual_parameter_candidates_expand_to_four_distinct_development_windows':True}
    # Coverage verification uses explicit canary metrics, not invented training results.
    canary=[comparison_metric(r,r['validation_starts'][0],[{'object':0,'old32':0.,'new648':0.,'within_cap':True}],{}) for r in added]
    assert verify_case_metrics(candidates,canary)
    refusals=[]
    for label in ('missing_case','duplicate_case','wrong_dataset','wrong_window'):
        changed=deepcopy(canary)
        if label=='missing_case':changed.pop()
        elif label=='duplicate_case':changed.append(changed[0])
        elif label=='wrong_dataset':changed[0]['dataset_id']='other'
        elif label=='wrong_window':changed[0]['index']+=1
        try:verify_case_metrics(candidates,changed)
        except ValueError as error:refusals.append({'case':label,'failure':str(error)})
        else:raise AssertionError(label)
    for label in ('boolean_window','duplicate_window','train_overlap','window_beyond_trace','undeclared_validation','supplied_case_key'):
        changed=deepcopy(candidates)
        if label=='boolean_window':changed[0]['development_windows']=[True]
        elif label=='duplicate_window':changed[0]['development_windows']=[900,900]
        elif label=='train_overlap':changed[0]['qualified_train_starts']+=[900]
        elif label=='window_beyond_trace':changed[0]['development_windows']=changed[0]['validation_starts']=[2999]
        elif label=='undeclared_validation':changed[0]['validation_starts']=[2800]
        elif label=='supplied_case_key':changed[0]['development_case']='old-demo'
        try:validation_rows(changed)
        except ValueError as error:refusals.append({'case':label,'failure':str(error)})
        else:raise AssertionError(label)
    checks['missing_duplicate_or_misbound_metrics_and_invalid_window_declarations_refused']=True
    result={'status':'EXPLICIT_DEVELOPMENT_CASES_AND_LEGACY_COMPATIBILITY_VERIFIED','checks':checks,
        'actual_legacy_dataset_count':len(rows),'actual_legacy_development_case_count':len(expected),
        'new_parameter_case_ids':[case_key(r) for r in added],'refusals':refusals,
        'synthetic_canaries_are_only_coverage_validator_inputs':True,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'module_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('development_cases.py','development_baseline.py')},
        'scope':'Real legacy manifests/selected records and actual authored candidate identities; malformed coverage canaries do not constitute neural predictions, CUDA certificates, new training or quality evidence.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
