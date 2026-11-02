"""Reject external dynamics courses before data/GPU allocation."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.training_scope import load_scope,validate_rows
    scope=load_scope(ROOT)
    manifest=json.loads((ROOT/'reports/shared_normal_648_v100/data_manifest.json').read_text())
    actual=validate_rows(manifest['scenes'],scope)
    assert actual['scheduled_official_demo_count']==33 and actual['target_official_demo_count']==42
    rejected=[]
    for demo in scope['excluded_demos']+['unknown.unreviewed_demo']:
        try:validate_rows([{'dataset_id':'unit_external','demo':demo,'loader':'mixed'}],scope)
        except ValueError:rejected.append(demo)
        else:raise AssertionError(demo)
    try:validate_rows([{'dataset_id':'hidden_external','demo':None,'loader':'mixed'}],scope)
    except ValueError:rejected.append('unnamed_external_bypass')
    else:raise AssertionError('Unnamed external scene accepted')
    for demo in ('multiphysics.example_rigid_soft_contact','multiphysics.example_softbody_dropping_to_cloth','multiphysics.example_softbody_gift'):
        assert demo in actual['scheduled_official_demos']
    result={'status':'PURE_VBD_SCOPE_POSITIVE_AND_EXTERNAL_REJECTION_PASS',**actual,
        'all_nine_external_examples_rejected':True,'rejected_cases':rejected,
        'same_model_multi_object_interactions_kept':True,'new_optimizer_updates':0,'new_training_admissions':0,
        'scope_note':'Training manifest membership checks, before CUDA setup. Does not add training coverage or certify complete native quality.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='scheduled_official_demos'},indent=2))


if __name__=='__main__':main()
