"""Read actual admission, optimizer and convergence progress without CUDA."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=read(args.plan);out=Path(plan['report_directory']);root=Path(plan['root'])
    journal=read(out/'pipeline_journal.json') or {};admissions=[]
    for dataset in plan['new_datasets']:
        name=dataset['dataset_id'];proof=read(out/(name+'_cuda.json'))
        observations=proof.get('cases',[]) if proof else []
        if proof is None:
            log=out/(name+'_profile_cuda.log')
            if log.exists():
                for line in log.read_text(errors='replace').splitlines():
                    if not line.startswith('{'):continue
                    try:item=json.loads(line)
                    except json.JSONDecodeError:continue
                    if 'index' in item and item.get('optimizer_step_executed') is False:observations.append(item)
        admissions.append({'dataset':name,'status':proof['status'] if proof else 'PENDING_OR_RUNNING',
            'observed_complete_two_hop_windows':[case['index'] for case in observations],
            'required_windows':dataset['preflight_windows'],
            'observed_max_process_gpu_mib':max((case.get('observed_process_gpu_mib',0) for case in observations),default=None),
            'failure':proof.get('failure') if proof else None})
    path=root/'reports'/plan['next_stage']/'training.json';training=read(path)
    samples=training.get('optimization_samples',[]) if training else []
    resumed=training.get('joint_course_origin_updates',training.get('resumed_valid_updates',0)) if training else None
    new_samples=[sample for sample in samples if sample['update']>resumed] if training else []
    manifest=read(root/'reports'/plan['next_stage']/'data_manifest.json')
    result={'pipeline_status':journal.get('status'),'planned_official_pure_vbd_demos':42,
        'planned_total_datasets':69,'dataset_count_admitted_for_combined_training':len(manifest['scenes']) if manifest else 0,
        'training_status':training.get('status') if training else 'NOT_STARTED',
        'inherited_optimizer_updates':resumed,'actual_new_optimizer_updates':len(new_samples),
        'current_trial_optimizer_updates':training.get('current_trial_optimizer_updates',0) if training else 0,
        'restored_checkpoint_update':training.get('resumed_valid_updates') if training else None,
        'optimizer':training.get('optimizer') if training else None,
        'resource_budget':training.get('resource_budget') if training else None,
        'gradient_normalization':training.get('gradient_normalization','clip') if training else None,
        'early_contact_cpu_monitor':read(out/'early_contact_cpu_monitor.json'),
        'actual_newly_updated_datasets':sorted({sample['dataset'] for sample in new_samples}),
        'fixed_validation_monitor_count':len(training.get('loss_monitor_history',[])) if training else 0,
        'loss_convergence':training.get('loss_convergence') if training else None,
        'selected_update':training.get('selected_step') if training else None,
        'inference_checkpoint_exported':(path.parent/'inference_checkpoint.json').exists(),
        'cuda_admissions':admissions,'failure':journal.get('failure'),
        'scope':'Partial probe observations are not dataset admission or optimizer updates. Convergence applies only to the declared fixed validation windows; native long-rollout quality remains separate.'}
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
