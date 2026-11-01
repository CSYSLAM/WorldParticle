"""Freeze only an actually sampled and validated shared calibration checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from wp_vbd.mixed_solver import MixedSolver


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report-dir',type=Path,default=ROOT/'reports/shared_constitutive_v21');p.add_argument('--checkpoint-dir',type=Path,default=ROOT/'checkpoints/shared_constitutive_v21');p.add_argument('--parent',type=Path,default=ROOT/'checkpoints/shared_hierarchy_v20/shared_strict.pt');p.add_argument('--rejected-updates',type=int,default=108)
    p.add_argument('--coverage-final',action='store_true',help='Freeze the final actually trained state when every per-object cap passes; keep the strict mean-improvement trial unchanged')
    args=p.parse_args()
    directory=args.report_dir.resolve();report=json.loads((directory/'training.json').read_text())
    assert report['status']=='TRAINING_COMPLETED'
    if args.coverage_final:
        selected=report['completed_updates'];metrics=next(v for v in report['history'] if v['update']==selected)
        assert metrics['eligible'],'Coverage never bypasses the per-object regression caps'
        source=args.checkpoint_dir.resolve()/'last.pt';expected_counts=report['sampled_updates']
    else:
        assert report['selected_step']>0,'An unselected strict trial cannot become a strict candidate'
        selected=report['selected_step'];source=args.checkpoint_dir.resolve()/'shared.pt';expected_counts=report['selected_checkpoint_sampled_updates']
        metrics=next(v for v in report['history'] if v['update']==selected)
    stored=torch.load(source,weights_only=True,map_location='cpu')
    assert stored['step']==selected and stored['sampled_updates']==expected_counts
    assert all(count>0 for count in stored['sampled_updates'].values())
    parent_path=args.parent;parent=torch.load(parent_path,weights_only=True,map_location='cpu')
    assert stored['parent_checkpoint_sha256']==hashlib.sha256(parent_path.read_bytes()).hexdigest()
    trainable=set(report['trainable_parameter_names'])
    assert all(torch.equal(value,stored['model'][name]) for name,value in parent['model'].items() if name not in trainable)
    model=MixedSolver(stored['config']['model']);model.load_state_dict(stored['model'])
    assert model.protected_response.coarse_response.scope=='active_contact'
    weight_norm=sum(float(p.double().square().sum()) for p in model.protected_response.coarse_response.parameters())**.5
    assert weight_norm>0
    data=json.loads((directory/'data_manifest.json').read_text());examples=set();contracts=set();samples=[]
    for row in data['scenes']:
        key=row.get('dataset_id',str(row.get('index')))
        count=stored['sampled_updates'].get(key,0)
        if not count:continue
        path=ROOT/row['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        with np.load(path,allow_pickle=False) as archive:metadata=json.loads(str(archive['metadata']))
        if metadata.get('official_demo'):examples.add(metadata['official_demo'])
        contracts.add(metadata.get('contract','unspecified'))
        samples.append({'dataset':key,'updates':count,'official_demo':metadata.get('official_demo')})
    contact_ids={v['dataset_id'] for v in data['scenes'] if v.get('demo') in {'vbd.example_vbd_rigid_rigid_contact','contacts.example_balance_bird','contacts.example_domino_spiral','basic.example_basic_shapes'} and v['split']=='train_temporal_prefix_and_validation_suffix'}
    new_samples=[v for v in report['optimization_samples'] if v['update']<=stored['step'] and v['dataset'] in contact_ids]
    assert new_samples and any(v['gradient_norm']>0 for v in new_samples)
    target=source.with_name('shared_coverage.pt' if args.coverage_final else 'shared_strict.pt')
    if target.exists():raise FileExistsError('Frozen candidates are immutable')
    shutil.copyfile(source,target)
    selected_samples=[v for v in report['optimization_samples'] if v['update']<=stored['step']]
    result={'status':'CANDIDATE_FROZEN_FOR_TASK_CHECKS','checkpoint':str(target.relative_to(ROOT)),'checkpoint_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'parent_checkpoint_sha256':stored['parent_checkpoint_sha256'],'selected_new_updates':stored['step'],'completed_current_trial_updates':report['completed_updates'],'rejected_previous_trial_updates':args.rejected_updates,'total_current_stage_optimizer_updates':args.rejected_updates+report['completed_updates'],'trained_official_demo_count':len(examples),'trained_official_demos':sorted(examples),'selected_checkpoint_datasets':samples,'new_contact_samples_with_nonzero_gradient':sum(v['gradient_norm']>0 for v in new_samples),'contact_nonzero_gradient_updates_by_dataset':{key:sum(v['dataset']==key and v['gradient_norm']>0 for v in new_samples) for key in sorted(contact_ids)},'nonzero_gradient_updates_by_dataset':{key:sum(v['dataset']==key and v['gradient_norm']>0 for v in selected_samples) for key in sorted(expected_counts)},'new_head_weight_norm':weight_norm,'frozen_inherited_parameters_bitexact':True,'inherited_parameters_allowed_to_train':sorted(trainable&parent['model'].keys()),'active_neural_parameters':sum(p.numel() for p in model.protected_response.parameters()),'contracts_represented_in_training_data':sorted(contracts),'best_relative_validation_score':report['best_relative_validation_score'],'full_vbd_prediction_calls':0,'scope':'Shared typed hierarchy with active-contact coarse response. Only the explicitly listed inherited parameters are allowed to train. Gain is one outside active contact components; complementary inverse factor may change when listed as trainable. Actual optimizer sampling, nonzero gradients, complete native tasks, parameter generalization and real-time speed are reported separately.'}
    coverage_protocol='Coverage-first' in data['selection']
    result.update(selection_policy='Final trained coverage candidate after all object caps pass; mean improvement is not required; observed development selection under the user comparable-behavior criterion.' if args.coverage_final else data['selection'],strict_trial_selected_step=None if coverage_protocol else report['selected_step'],candidate_relative_validation_score=metrics['score'],all_object_validation_caps_passed=metrics['eligible'],candidate_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (directory/'checkpoint.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
