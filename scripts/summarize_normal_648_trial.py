"""Bind a terminal research trial to its real weights without claiming selection."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True)
    args=parser.parse_args()
    directory=ROOT/'reports'/args.stage;target=directory/'trial_outcome.json'
    if target.exists():raise FileExistsError(target)
    import torch
    from wp_vbd.training_scope import load_scope,validate_rows
    report_path=directory/'training.json';manifest_path=directory/'data_manifest.json'
    report=json.loads(report_path.read_text());manifest=json.loads(manifest_path.read_text())
    assert report['status']=='TRAINING_COMPLETED','This summary requires a terminal completed producer'
    checkpoint=ROOT/'checkpoints'/args.stage/'last.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    samples=report['optimization_samples'];steps=report['completed_updates']
    assert stored['step']==len(samples)==steps and [s['update'] for s in samples]==list(range(1,steps+1))
    assert stored['data_manifest_sha256']==sha(manifest_path) and stored['model_config']==report['config']
    assert stored['model_config']['protected_width']==648 and report['active_neural_parameters']==46882811
    counts=Counter(s['dataset'] for s in samples)
    assert set(stored['sampled_updates'])==set(report['sampled_updates'])=={r['dataset_id'] for r in manifest['scenes']}
    assert all(counts[label]==count for label,count in stored['sampled_updates'].items())
    assert all(counts[label]==count for label,count in report['sampled_updates'].items())
    active=Counter(s['demo'] for s in samples if s.get('demo') and s['gradient_norm_before_clip']>0 and s['actual_max_gradient_scalar_changed'])
    scope=load_scope(ROOT);validate_rows(manifest['scenes'],scope)
    assert set(active)<=set(scope['target_demos'])
    inherited=report['resumed_valid_updates'];resume=report['resume_evidence']
    parent_path=ROOT/resume['report'];parent=json.loads(parent_path.read_text())
    assert sha(parent_path)==resume['report_sha256']
    assert samples[:inherited]==[s for s in parent['optimization_samples'] if s['update']<=inherited]
    validations=[]
    for row in report['validation_history']:
        failed=[{'demo':case['demo'],'index':case['index'],**obj,
                 'unchanged_cap':obj['old32']+.2*max(obj['old32'],.1)}
                for case in row['metrics'] for obj in case['objects'] if not obj['within_cap']]
        covered=set(manifest['current_course_official_demos'])<=set(row['actually_learned_official_demos'])
        assert row['eligible']==(not failed and covered)
        validations.append({'update':row['update'],'eligible':row['eligible'],'score':row['score'],'failed_objects':failed})
    result={'status':'TERMINAL_RESEARCH_WEIGHTS_AND_ACTUAL_SAMPLES_VERIFIED','producer_status':report['status'],
            'completed_optimizer_calls':steps,'inherited_selected_calls':inherited,'new_optimizer_calls':steps-inherited,
            'selected_step_in_this_trial':report['selected_step'],'last_checkpoint':str(checkpoint.relative_to(ROOT)),
            'last_checkpoint_sha256':sha(checkpoint),'last_checkpoint_is_selected':report['selected_step']==steps,
            'actual_changed_weight_official_demo_count_in_last_weights':len(active),'active_official_samples':dict(sorted(active.items())),
            'validations':validations,'report_sha256':sha(report_path),'manifest_sha256':sha(manifest_path),
            'selected_parent_prefix_bitexact_in_sample_log':True,'new_optimizer_updates_by_this_audit':0,
            'scope':'Real training coverage of the terminal research weights only. Failed development caps remain failures; this audit exports no inference checkpoint and promotes no selected model. Complete native quality and realtime remain unproven.',
            'script_sha256':sha(Path(__file__))}
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='active_official_samples'},indent=2))


if __name__=='__main__':main()
