"""Audit current course paths and real selected coverage against pure scope."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'reports/shared_normal_648_v100/data_manifest.json')
    parser.add_argument('--selected-coverage',type=Path,default=ROOT/'reports/shared_normal_648_v96/training_coverage_step525.json')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/pure_vbd_scope_v103/current_course_audit.json')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    from wp_vbd.training_scope import load_scope,validate_rows
    scope=load_scope(ROOT);manifest=json.loads(args.manifest.read_text());summary=validate_rows(manifest['scenes'],scope)
    assert scope['newton_sha']==manifest['newton_sha']
    metadata_checks=[]
    for row in manifest['scenes']:
        if not row.get('demo'):continue
        for key in ('path','validation_path'):
            if not row.get(key):continue
            path=ROOT/row[key]
            with np.load(path,allow_pickle=False) as source:metadata=json.loads(str(source['metadata']))
            configuration=metadata.get('solver_configuration')
            if configuration is not None:
                assert not configuration.get('integrate_with_external_rigid_solver',False),row['dataset_id']
            metadata_checks.append({'dataset':row['dataset_id'],'path':row[key],
                'official_demo':metadata.get('official_demo',row['demo']),
                'external_rigid_integration':configuration.get('integrate_with_external_rigid_solver',False) if configuration else False,
                'configuration_recorded':configuration is not None})
    coverage=json.loads(args.selected_coverage.read_text())
    trained={r['id'] for r in coverage['examples'] if r['trained']}
    assert trained<=set(scope['target_demos']) and trained.isdisjoint(scope['excluded_demos'])
    result={'status':'PURE_VBD_SCOPE_CURRENT_COURSE_AND_SELECTED_PREFIX_AUDITED',**summary,
        'selected_checkpoint_step':coverage['selected_checkpoint_step'],'selected_checkpoint_sha256':coverage['checkpoint_sha256'],
        'actually_selected_trained_official_demo_count':len(trained),
        'remaining_pure_demos':sorted(set(scope['target_demos'])-trained),
        'remaining_pure_demo_count':len(set(scope['target_demos'])-trained),
        'excluded_external_demos':scope['excluded_demos'],'metadata_checks':metadata_checks,
        'scope_configuration_sha256':hashlib.sha256((ROOT/'configs/pure_vbd_demo_scope.json').read_bytes()).hexdigest(),
        'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'new_optimizer_updates':0,'new_training_admissions':0,
        'scope_note':'Current user-defined pure-VBD target is42. Historical51 reports remain unchanged; nine external-dynamics examples are excluded, not counted as trained. Executing standalone VBD paths does not include optional other-solver comparisons. Complete native task and realtime acceptance remain unproven.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='metadata_checks'},indent=2))


if __name__=='__main__':main()
