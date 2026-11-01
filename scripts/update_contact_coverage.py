"""Keep all 51 targets and derive training counts from a frozen shared artifact."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',default='shared_contact_suite_v22');args=p.parse_args()
    directory=ROOT/'reports'/args.stage;frozen=json.loads((directory/'checkpoint.json').read_text())
    registry=copy.deepcopy(json.loads((ROOT/'reports/all_vbd_integration_v20/registry.json').read_text()))
    trained=set(frozen['trained_official_demos']);counts={};current={}
    for row in frozen['selected_checkpoint_datasets']:
        if row['official_demo']:counts[row['official_demo']]=counts.get(row['official_demo'],0)+row['updates']
        if row['official_demo']:
            amount=frozen.get('current_stage_optimizer_datasets',{}).get(row['dataset'],row['updates'] if 'count_scope' not in frozen else 0)
            current[row['official_demo']]=current.get(row['official_demo'],0)+amount
    assert len(registry['examples'])==51
    for row in registry['examples']:
        row['active_checkpoint_optimizer_samples']=counts.get(row['id'],0)
        row['current_trial_optimizer_samples']=current.get(row['id'],0)
        row['current_training_status']='SAMPLED_IN_SELECTED_SHARED_CHECKPOINT' if row['id'] in trained else 'PENDING_QUALIFIED_INTEGRATION'
        if row['id'] in trained:row['next_gate']='complete_native_behavior_and_parameter_review; realtime_performance'
        row['target_training']=True
    registry.update(status='TRAINING_COVERAGE_DERIVED_FROM_FROZEN_CHECKPOINT',active_architecture='shared_constitutive_v21',actual_active_trained_demo_count=len(trained),checkpoint=frozen['checkpoint'],checkpoint_sha256=frozen['checkpoint_sha256'],target_training_count=51,sample_count_scope='Current selected checkpoint optimizer sampling with inherited typed backbone. Refer to checkpoint.json for the explicit trainable parameters and per-dataset nonzero gradient evidence. Complete native behavior and speed are independent gates.')
    if 'count_scope' in frozen:
        registry['sample_count_scope']=frozen['count_scope'];registry['current_trial_sampled_demo_count']=sum(v>0 for v in current.values())
    registry['physical_contact_adapters']={'vbd.example_vbd_rigid_rigid_contact':'stateless rigid-only; trained and native window task executed','contacts.example_balance_bird':'stateless rigid-only; trained; native task recorded separately','contacts.example_domino_spiral':'stateless rigid-only; trained; native propagation recorded separately','basic.example_basic_shapes':'stateless rigid-only; finite-budget data admitted; actual optimizer count comes only from this registry'}
    assert sum(row['active_checkpoint_optimizer_samples']>0 for row in registry['examples'])==len(trained)
    (directory/'registry.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'trained':len(trained),'target':51,'remaining':51-len(trained),'checkpoint_sha256':frozen['checkpoint_sha256']},indent=2))


if __name__=='__main__':main()
