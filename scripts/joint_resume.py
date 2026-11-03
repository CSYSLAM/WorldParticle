"""Validate an actual recorded joint-course prefix before optimizer scheduling."""
import copy
import random


def recorded_prefix(checkpoint,report,manifest,schedule,*,checkpoint_sha,report_sha,manifest_sha,audit_only=False):
    if schedule.get('schema')!='recorded_joint_optimizer_schedule_v1':raise ValueError('Declared joint optimizer schedule required')
    for key,value in [('source_checkpoint_sha256',checkpoint_sha),('source_report_sha256',report_sha),('data_manifest_sha256',manifest_sha)]:
        if schedule.get(key)!=value:raise ValueError('Optimizer schedule source changed: '+key)
    if checkpoint['data_manifest_sha256']!=manifest_sha or checkpoint['initial_checkpoint_sha256']!=manifest['initial_checkpoint_sha256']:
        raise ValueError('Continue the identical admitted course and initialization')
    if checkpoint['model_config']!=report['config'] or checkpoint['model_config']!=manifest['effective_model_config']:
        raise ValueError('Optimizer scheduling may not change the model/physics configuration')
    step=checkpoint['step']
    if schedule.get('source_step')!=step or not 0<step<=report['completed_updates']:raise ValueError('Actual recorded checkpoint prefix required')
    if not audit_only and (report['status']!='INTERRUPTED_FOR_OPTIMIZER_SCHEDULE' or step!=report['completed_updates']):
        raise ValueError('Stop and record the complete source checkpoint without losing recorded updates')
    if report['selected_step']!=0:raise ValueError('Already selected models need their existing export flow')
    origin=report.get('joint_course_origin_updates',report['resumed_valid_updates'])
    if origin!=manifest['selected_parent']['selected_updates'] or not origin<step:raise ValueError('Keep the original selected course origin')
    samples=copy.deepcopy([row for row in report['optimization_samples'] if row['update']<=step])
    counts=copy.deepcopy(checkpoint['sampled_updates'])
    if set(counts)!={row['dataset_id'] for row in manifest['scenes']} or sum(counts.values())!=step:
        raise ValueError('Every original dataset and optimizer call must survive continuation')
    if [row['update'] for row in samples]!=list(range(1,step+1)) or any(sum(s['dataset']==key for s in samples)!=value for key,value in counts.items()):
        raise ValueError('Checkpoint counts disagree with actual recorded optimization samples')
    random.Random().setstate(checkpoint['rng_state'])
    monitors=copy.deepcopy([row for row in report['loss_monitor_history'] if row['after_update']<=step])
    if not monitors or monitors[0]['after_update']!=origin or any((row['after_update']-origin)%len(counts) for row in monitors):
        raise ValueError('Keep the real baseline and complete-course fixed validation history')
    lowest=copy.deepcopy(report.get('lowest_fixed_validation'))
    if lowest and lowest['update']>step:raise ValueError('A later candidate may not be silently inherited by an earlier prefix')
    return {'origin':origin,'step':step,'samples':samples,'counts':counts,'monitors':monitors,'lowest':lowest,
        'validation_history':copy.deepcopy([row for row in report['validation_history'] if row['update']<=step]),
        'baseline_policies':copy.deepcopy(report['development_comparison_policy']['per_demo_physical_overrides']),
        'schedule':copy.deepcopy(schedule),'later_source_calls_not_inherited':report['completed_updates']-step,
        'audit_only':audit_only}
