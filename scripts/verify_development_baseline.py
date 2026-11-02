"""Reproduce the later-course comparator reset from actual v96 evidence."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.development_baseline import extend_policies,recorded_policies,validate_policy
    old_path=ROOT/'reports/shared_normal_648_v92/training.json';old=json.loads(old_path.read_text())
    path=ROOT/'reports/shared_normal_648_v96/pretraining_development.json';proof=json.loads(path.read_text())
    manifest=json.loads((ROOT/'reports/shared_normal_648_v96/data_manifest.json').read_text())
    inherited=extend_policies(old,manifest['scenes'],proof['config'])
    actual=recorded_policies(proof['metrics'],proof['development_comparison_policy'])
    assert inherited==actual
    gift='multiphysics.example_softbody_gift'
    expected={'self_retain_accepted_primal_iterate':True,'self_geometric_step_cap':True,'contact_metric_ray_step':True}
    assert actual[gift]==expected
    # This fixture represents a FUTURE selected record only to test policy
    # inheritance. No v96 selected checkpoint or coverage is invented.
    fixture={'status':'TRAINING_COMPLETED','selected_step':1,
             'validation_history':[{'update':1,'eligible':True,'metrics':deepcopy(proof['metrics'])}],
             'development_comparison_policy':deepcopy(proof['development_comparison_policy'])}
    extended=deepcopy(manifest['scenes'])+[{'dataset_id':'unit_only_new_asset','demo':'unit.new_asset'}]
    next_policies=extend_policies(fixture,extended,proof['config'])
    assert all(next_policies[key]==value for key,value in actual.items())
    assert next_policies[gift]==expected and next_policies['unit.new_asset']==expected
    assert all(next_policies[key]=={} for key in actual if key!=gift)
    legacy_no_configuration_migration={key:{} for key in next_policies}
    assert legacy_no_configuration_migration[gift]!=next_policies[gift]
    # A serialized per-case policy is authoritative even if a later course
    # changes the default physical policy for newly introduced cases.
    serialized=deepcopy(fixture)
    for row in serialized['validation_history'][0]['metrics']:
        row['baseline_physical_overrides']=actual[row['demo']]
    serialized.pop('development_comparison_policy')
    disabled=extend_policies(serialized,extended,{})
    assert disabled[gift]==expected and disabled['unit.new_asset']=={}
    failed={**deepcopy(fixture),'status':'FAILED_WITH_RETAINED_WEIGHTS','completed_updates':2,'failure':'unit-only rejected later sample'}
    assert extend_policies(failed,extended,proof['config'])==next_policies
    # Actual failed v96 producer retains an eligible525 prefix. Its rejected
    # later calls do not change any comparator inherited from that prefix.
    terminal_path=ROOT/'reports/shared_normal_648_v96/training.json'
    terminal=json.loads(terminal_path.read_text())
    assert terminal['status']=='FAILED_WITH_RETAINED_WEIGHTS' and terminal['selected_step']==525 and terminal['completed_updates']==582
    real=extend_policies(terminal,manifest['scenes'],{**terminal['config'],'elastic_prestress_metric':True})
    assert real==actual
    rejected=[]
    for name,call in (
        ('running_parent',lambda:extend_policies({**fixture,'status':'RUNNING'},extended,proof['config'])),
        ('failed_parent_without_failure',lambda:extend_policies({**failed,'failure':None},extended,proof['config'])),
        ('selected_beyond_completed_calls',lambda:extend_policies({**failed,'completed_updates':0},extended,proof['config'])),
        ('missing_selected_parent',lambda:extend_policies({**fixture,'selected_step':0},extended,proof['config'])),
        ('dropped_inherited_comparator',lambda:extend_policies(fixture,[],proof['config'])),
        ('unrecorded_matched_policy',lambda:recorded_policies([{'demo':gift,'comparison_baseline':'old32_matched_physical_policy'}],{})),
        ('neural_configuration_override',lambda:validate_policy({'protected_width':648})),
        ('nonboolean_physical_setting',lambda:validate_policy({'contact_metric_ray_step':1}))):
        try:call()
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    result={'status':'DEVELOPMENT_COMPARATOR_INHERITANCE_REGRESSION_PASS',
            'actual_v96_policy_matches_new_preparation_rule':True,'gift_comparison_policy':expected,
            'legacy_rule_would_reset_gift_on_unchanged_runtime_extension':True,
            'unchanged_inherited_comparators':len(actual),'future_fixture_cases':len(next_policies),
            'actual_failed_v96_selected_prefix_policy_preserved':True,'failed_parent_selected_step':525,
            'unselected_parent_calls_excluded':57,
            'fixture_scope':'Synthetic selected record for serialization/inheritance only; no actual v96 selection or new asset admission.',
            'invalid_cases_rejected':rejected,'new_optimizer_updates':0,'new_training_admissions':0,
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,ROOT/'src/wp_vbd/development_baseline.py',Path(__file__))},
            'scope':'Real v96 comparator provenance and a clearly synthetic later extension. Original comparisons remain fixed; tests add no training or native quality.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
