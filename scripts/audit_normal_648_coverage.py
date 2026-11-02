"""Count actual changed-weight samples in an immutable 648-wide export."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',type=Path,default=ROOT/'reports/shared_normal_648_v84/inference_checkpoint.json')
    parser.add_argument('--output-prefix',type=Path,default=ROOT/'reports/shared_normal_648_v84/training_coverage')
    parser.add_argument('--scope',choices=('pure_vbd','historical_all51'),default='pure_vbd')
    args=parser.parse_args()
    import torch
    evidence=json.loads(args.export.read_text())
    checkpoint=ROOT/evidence['checkpoint'];raw=checkpoint.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==evidence['checkpoint_sha256']
    stored=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
    report_path=ROOT/stored['source_training_report']
    assert digest(report_path)==stored['source_training_report_sha256']==evidence['source_training_report_sha256']
    report=json.loads(report_path.read_text())
    manifest_path=report_path.parent/'data_manifest.json'
    assert digest(manifest_path)==stored['data_manifest_sha256']
    assert stored['config']['model']['protected_width']==648
    selected=stored['step']
    assert selected==evidence['selected_updates']
    assert any(v['update']==selected and v['eligible'] for v in report['validation_history'])
    samples=[s for s in report['optimization_samples'] if s['update']<=selected]
    assert [s['update'] for s in samples]==list(range(1,selected+1))
    counts=Counter(s['dataset'] for s in samples)
    assert all(counts[label]==count for label,count in stored['sampled_updates'].items())
    changed=[s for s in samples if s['gradient_norm_before_clip']>0 and s['actual_max_gradient_scalar_changed']]
    positive=Counter(s['demo'] for s in changed if s.get('demo'))
    assert sorted(positive)==stored['trained_official_demos']==evidence['trained_official_demos']
    embedded_counts='active_weight_official_optimizer_samples' in stored
    if embedded_counts:
        assert stored['active_weight_official_optimizer_samples']==dict(positive)
        assert stored['sampled_official_updates']==dict(Counter(s['demo'] for s in samples if s.get('demo')))
    inventory=json.loads((ROOT/'reports/official_demos/coverage.json').read_text())
    target_ids={r['id'] for r in inventory['examples']}
    assert len(target_ids)==51 and set(positive)<=target_ids
    active_targets=target_ids
    if args.scope=='pure_vbd':
        from wp_vbd.training_scope import load_scope
        active_targets=set(load_scope(ROOT)['target_demos'])
        assert set(positive)<=active_targets,'An excluded external demo entered the current selected model'
    rows=[]
    for identifier in sorted(target_ids):
        rows.append({'id':identifier,'target_training':identifier in active_targets,
                     'actual_sampled_training_updates':positive[identifier],
                     'trained':positive[identifier]>0,
                     'inference_acceptance':'NOT_YET_FULLY_QUALIFIED_FOR_SELECTED_648_CHECKPOINT',
                     'current_training_status':'EXCLUDED_EXTERNAL_SOLVER_BY_USER_SCOPE' if identifier not in active_targets else 'SAMPLED_BY_ACTIVE_ARCHITECTURE' if positive[identifier] else 'PENDING_648_CHANGED_WEIGHT_TRAINING'})
    result={'status':'SELECTED_648_ACTUAL_WEIGHT_ANCESTRY_AUDITED','candidate_count':51,
            'active_scope':args.scope,'target_training_count':len(active_targets),'excluded_external_demo_count':51-len(active_targets),
            'training_architecture':stored['architecture']+'_width648',
            'checkpoint':evidence['checkpoint'],'checkpoint_sha256':evidence['checkpoint_sha256'],
            'training_report':str(report_path.relative_to(ROOT)),
            'training_report_sha256':digest(report_path),'selected_checkpoint_step':selected,
            'optimizer_count_scope':'Selected prefix samples with nonzero gradient and actual parameter scalar change; resumed prefix counted once',
            'actual_optimizer_calls':len(samples),'positive_changed_weight_samples':len(changed),
            'initial_nonofficial_probe_updates':evidence['initial_nonofficial_probe_updates'],
            'actually_sampled_in_shared_training':len(positive),'not_yet_trained':len(active_targets-set(positive)),
            'all_trained':active_targets<=set(positive),'all_inference_accepted':False,
            'historical_neural_coverage_inherited':False,
            'official_demo_counts_embedded_and_verified':embedded_counts,
            'scope':'One selected648-wide model only. Short native execution and development endpoint caps do not certify complete trajectories, held-out parameter response, visual quality or physical realtime.',
            'examples':rows}
    args.output_prefix.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.json','.csv'):
        if args.output_prefix.with_suffix(suffix).exists():raise FileExistsError(args.output_prefix.with_suffix(suffix))
    args.output_prefix.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    with args.output_prefix.with_suffix('.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='examples'},indent=2))


if __name__=='__main__':main()
