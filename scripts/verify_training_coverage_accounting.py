"""Check coverage classification with unit ledgers and an immutable real prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.training_scope import load_scope,changed_weight_coverage
    scope=load_scope(ROOT);official=scope['target_demos'][0];custom='research.native_five_families'
    def entry(update,demo,dataset,norm=1.,changed=True):
        return {'update':update,'demo':demo,'dataset':dataset,'gradient_norm_before_clip':norm,
                'actual_max_gradient_scalar_changed':changed}
    # Deliberately synthetic unit classification inputs. These are not
    # optimizer evidence or a GPU/admission report.
    unit=[entry(1,official,'official'),entry(2,custom,'custom_A'),entry(3,custom,'custom_B',0.),
          entry(4,custom,'custom_B',changed=False),entry(5,custom,'custom_B'),entry(6,None,'replay')]
    early=changed_weight_coverage(unit,scope,selected_step=4)
    late=changed_weight_coverage(unit,scope,selected_step=5)
    assert early['official_demos']==late['official_demos']==[official]
    assert early['custom_pure_vbd_demos']==late['custom_pure_vbd_demos']==[custom]
    assert early['custom_pure_vbd_datasets']==['custom_A'] and late['custom_pure_vbd_datasets']==['custom_A','custom_B']
    assert not {'custom_A','custom_B'}<=set(early['custom_pure_vbd_datasets'])
    invalid=[]
    for label,record in [('excluded',entry(1,scope['excluded_demos'][0],'excluded')),
                         ('unknown',entry(1,'unknown.demo','unknown')),
                         ('nonfinite',entry(1,official,'official',float('nan'))),
                         ('negative',entry(1,official,'official',-1.)),
                         ('nonboolean_change',entry(1,official,'official',changed='true'))]:
        try:changed_weight_coverage([record],scope)
        except ValueError:invalid.append(label)
        else:raise AssertionError('Invalid unit ledger accepted: '+label)
    actual_path=ROOT/'reports/shared_normal_648_v228/training_first_selected897_snapshot.json'
    actual=json.loads(actual_path.read_text());proof=json.loads((actual_path.parent/'first_selected897_verified.json').read_text())
    coverage=changed_weight_coverage(actual['optimization_samples'],scope,selected_step=897)
    old=sorted({s['demo'] for s in actual['optimization_samples'] if s['update']<=897 and s.get('demo')
                and s['gradient_norm_before_clip']>0 and s['actual_max_gradient_scalar_changed']})
    assert coverage['official_demos']==old==proof['trained_pure_demos'] and len(old)==41
    assert not coverage['custom_pure_vbd_demos'] and not coverage['custom_pure_vbd_datasets']
    result={'status':'REAL_SELECTED_PREFIX_AND_UNIT_COVERAGE_CLASSIFICATION_PASS',
        'real_selected_update':897,'real_selected_official_demo_count':41,
        'real_selected_custom_pure_vbd_demo_count':0,'real_selected_coverage_unchanged':True,
        'unit_only_custom_dataset_selection_requires_both_positive_changed_samples':True,
        'unit_only_invalid_ledgers_refused':invalid,
        'real_prefix_snapshot_sha256':hashlib.sha256(actual_path.read_bytes()).hexdigest(),
        'new_optimizer_updates':0,'new_training_admissions':0,'actual_custom_training_added':False,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Immutable actual897 selected41 prefix is reclassified exactly; synthetic ledgers test accounting rules only. No synthetic fixture is training evidence or a CUDA/admission certificate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
