"""Extend the ordinary648 course with two qualified mixed assets and old replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-stage',default='shared_normal_648_v84')
    parser.add_argument('--report',type=Path,default=ROOT/'reports/shared_normal_648_v88/data_manifest.json')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    parent=ROOT/'reports'/args.parent_stage
    evidence=json.loads((parent/'inference_checkpoint.json').read_text())
    producer=json.loads((parent/'training.json').read_text())
    assert producer['status']=='TRAINING_COMPLETED' and producer['selected_step']==producer['completed_updates']==evidence['selected_updates']
    assert digest(parent/'training.json')==evidence['source_training_report_sha256']
    trial=ROOT/evidence['source_trial_checkpoint']
    assert digest(trial)==evidence['source_trial_checkpoint_sha256']
    manifest=copy.deepcopy(json.loads((parent/'data_manifest.json').read_text()))
    old_rows=manifest['scenes']
    full=json.loads((ROOT/'reports/shared_particle_hanging_v63/data_manifest.json').read_text())['current_optimization_scenes']
    additional=[];proofs={}
    pairs={'soft_rigid_train_default':'soft_rigid_full_backbone_cuda.json',
           'soft_rigid_mix_train_default':'soft_rigid_mix_full_backbone_cuda.json'}
    for label,filename in pairs.items():
        row=copy.deepcopy(next(r for r in full if r['dataset_id']==label))
        proof_path=parent/filename;proof=json.loads(proof_path.read_text())
        assert proof['status']=='PASS' and proof['device']=='cuda:0'
        assert proof['checkpoint_sha256']==evidence['checkpoint_sha256']
        assert proof['data_sha256']==row['sha256']==digest(ROOT/row['path'])
        assert all(r['gradient_scope']=='full_shared_backbone' and max(r['active_dynamic_particle_body_rows'])>0
                   and all(r['module_gradient_norms'][name]>0 for name in ('protected_response.hierarchy.encoder','protected_response.hierarchy.decoder','protected_response.hierarchy.material')) for r in proof['results'])
        assert proof['gpu_resource_budget']['observed_process_max_mib']<=12*1024
        stat=(ROOT/row['path']).stat()
        row.update(loader='mixed',admitted_file_stat={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns})
        additional.append(row);proofs[str(proof_path.relative_to(ROOT))]=digest(proof_path)
    rows=additional+old_rows
    assert len({r['dataset_id'] for r in rows})==len(rows)==52
    for row in rows:
        assert digest(ROOT/row['path'])==row['sha256']
        if row.get('validation_path'):assert digest(ROOT/row['validation_path'])==row['validation_sha256']
    demos=sorted({r['demo'] for r in rows if r.get('demo')})
    assert len(demos)==28 and set(evidence['trained_official_demos'])<set(demos)
    manifest.update(status='NORMAL_COURSE_EXTENSION_PREPARED_NOT_TRAINED',
                    scenes=rows,current_course_official_demos=demos,current_course_demo_count=len(demos),
                    current_course_dataset_count=len(rows),inherited_selected_official_demos=evidence['trained_official_demo_count'],
                    old32_demo_coverage_inherited=0,
                    deferred_previous_dataset_ids=sorted(set(manifest['deferred_previous_dataset_ids'])-set(pairs)),
                    selected_parent={'checkpoint':str(trial.relative_to(ROOT)),'checkpoint_sha256':digest(trial),
                                     'report':str((parent/'training.json').relative_to(ROOT)),'report_sha256':digest(parent/'training.json'),
                                     'inference_checkpoint_sha256':evidence['checkpoint_sha256'],'selected_updates':evidence['selected_updates']},
                    new_dataset_preflight_sha256=proofs,
                    scope='Continue the same selected648-wide model and Adam state with two qualified ordinary mixed assets plus unchanged26-demo replay. No new coverage until changed-weight samples and expanded development selection pass. All51 targets and full native quality/realtime remain required.')
    manifest['source_manifests_sha256'][str((parent/'data_manifest.json').relative_to(ROOT))]=digest(parent/'data_manifest.json')
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('scenes','current_course_official_demos')},indent=2))


if __name__=='__main__':main()
