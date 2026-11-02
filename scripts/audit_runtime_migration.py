"""Audit runtime migration provenance and unchanged inherited development caps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',default='shared_normal_648_v96')
    parser.add_argument('--worker',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    from wp_vbd.development_baseline import extend_policies,recorded_policies
    if args.report.exists():raise FileExistsError(args.report)
    directory=ROOT/'reports'/args.stage;worker=ROOT/args.worker
    manifest_path=directory/'data_manifest.json';manifest=json.loads(manifest_path.read_text())
    proof_path=directory/'pretraining_development.json';proof=json.loads(proof_path.read_text())
    assert proof['status']=='EFFECTIVE_RUNTIME_DEVELOPMENT_PASS'
    assert proof['new_optimizer_updates']==proof['new_training_admissions']==proof['full_vbd_prediction_calls']==0
    assert proof['data_manifest_sha256']==digest(manifest_path)
    assert proof['config']==manifest['effective_model_config']
    assert proof['source_git_commit']==subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()
    assert proof['script_sha256']==digest(worker/'scripts/train_normal_shared_648.py')
    assert proof['module_sha256']=={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}
    parent=manifest['selected_parent'];parent_path=ROOT/parent['report'];prior=json.loads(parent_path.read_text())
    assert digest(parent_path)==parent['report_sha256']
    assert digest(ROOT/parent['checkpoint'])==parent['checkpoint_sha256']==proof['parent_checkpoint_sha256']
    assert proof['parent_selected_step']==prior['selected_step']==parent['selected_updates']
    selected=next(r for r in prior['validation_history'] if r['update']==prior['selected_step'] and r['eligible'])
    inherited={r['demo']:r for r in selected['metrics']}
    inherited_policies=recorded_policies(selected['metrics'],prior.get('development_comparison_policy',{}))
    actual_policies=recorded_policies(proof['metrics'],proof['development_comparison_policy'])
    expected_policies=extend_policies(prior,manifest['scenes'],proof['config'])
    assert actual_policies==expected_policies
    if manifest.get('development_baseline_policies'):assert actual_policies==manifest['development_baseline_policies']
    actual={r['demo']:r for r in proof['metrics']}
    expected={r.get('demo') or 'coupled_replay' for r in manifest['scenes']}
    assert len(actual)==len(proof['metrics']) and set(actual)==expected
    assert set(manifest['current_course_official_demos'])<=set(actual)
    assert proof['all_mobile_objects_within_existing_caps']
    objects=0
    for demo,row in actual.items():
        assert row['objects']
        for obj in row['objects']:
            assert math.isfinite(obj['old32']) and math.isfinite(obj['new648'])
            assert obj['within_cap'] and obj['new648']<=obj['old32']+.2*max(obj['old32'],.1)
            objects+=1
        if demo in inherited:
            old=inherited[demo]
            assert actual_policies[demo]==inherited_policies[demo]
            assert row['index']==old['index']
            assert {o['object']:o['old32'] for o in row['objects']}=={o['object']:o['old32'] for o in old['objects']},demo
        else:assert row['comparison_baseline']=='old32_matched_physical_policy'
    baseline=proof['development_comparison_policy']
    assert digest(ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt')==baseline['old32_checkpoint_sha256']
    if manifest.get('development_baseline_checkpoint_sha256'):assert manifest['development_baseline_checkpoint_sha256']==baseline['old32_checkpoint_sha256']
    for path,sha in manifest['new_dataset_preflight_sha256'].items():
        p=ROOT/path;assert digest(p)==sha
        r=json.loads(p.read_text());assert r['status']=='PASS' and r['device']=='cuda:0'
        assert r['effective_model_config']==proof['config']
        assert r['implementation_sha256']==proof['module_sha256']
        assert r['new_optimizer_updates']==r['new_training_admissions']==r['full_vbd_prediction_calls']==0
    result={'status':'RUNTIME_MIGRATION_AND_UNCHANGED_INHERITED_CAPS_AUDITED',
            'manifest_sha256':digest(manifest_path),'pretraining_development_sha256':digest(proof_path),
            'source_worker':str(worker.relative_to(ROOT)),'source_commit':proof['source_git_commit'],
            'parent_selected_step':proof['parent_selected_step'],'parent_completed_updates':prior['completed_updates'],
            'unselected_parent_calls_not_inherited':prior['completed_updates']-prior['selected_step'],
            'inherited_development_cases_with_exact_original_baseline_errors':len(inherited),
            'all_development_cases':len(actual),'mobile_object_caps_checked':objects,
            'planned_official_demo_count':manifest['current_course_demo_count'],
            'actually_trained_selected_official_demo_count':manifest['inherited_selected_official_demos'],
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'effective_model_configuration_overrides':manifest['model_configuration_overrides'],
            'per_demo_comparison_physical_overrides':actual_policies,
            'script_sha256':digest(Path(__file__)),
            'scope':'Exact inherited baseline errors/indices and unchanged caps, matching effective runtime/source hashes, selected parent provenance and all scheduled development cases. This admits a training experiment; it does not add coverage or certify native tasks, CPU domain, held-out parameters or realtime.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
