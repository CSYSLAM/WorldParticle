"""Observe an owned training process and emit progress/validation/health events.

This watcher creates no CUDA context and changes no model, optimizer or frozen
worker files. A long computation and deliberate duty-cycle sleep are distinct
from missing process activity. Alerts request review; they never kill a job.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time


def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return None


def atomic(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(path)


def process(pid,worker,expected_script):
    if not pid:return {'alive':False,'identity_matches':False}
    base=Path('/proc')/str(pid)
    try:
        command=base.joinpath('cmdline').read_bytes().decode().rstrip('\0').split('\0')
        fields=base.joinpath('stat').read_text().rsplit(') ',1)[1].split()
        identity=base.joinpath('cwd').resolve()==worker and any(Path(arg).name==expected_script for arg in command)
        return {'pid':pid,'alive':fields[0]!='Z','identity_matches':identity,'state':fields[0],
            'start_ticks':int(fields[19]),'cpu_seconds':(int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK'),
            'rss_bytes':int(fields[21])*os.sysconf('SC_PAGE_SIZE'),'wait_channel':base.joinpath('wchan').read_text().strip()}
    except (FileNotFoundError,ProcessLookupError,PermissionError):return {'pid':pid,'alive':False,'identity_matches':False}


def snapshot(plan):
    out=Path(plan['report_directory']);worker=Path(plan['worker'])
    journal=read(out/'pipeline_journal.json') or {}
    report_path=worker/'reports'/plan['next_stage']/'training.json';report=read(report_path) or {}
    launch=read(out/'launch_active.json') or read(out/'launch_reviewed.json') or read(out/'launch.json') or {}
    child=process(journal.get('current_child_pid'),worker,'train_normal_shared_648.py')
    parent=process(launch.get('pid'),worker,plan.get('coordinator_script','run_joint_native_course.py'))
    resumed=report.get('joint_course_origin_updates',report.get('resumed_valid_updates',0));completed=report.get('completed_updates',0)
    samples=[s for s in report.get('optimization_samples',[]) if s['update']>resumed]
    last=samples[-1] if samples else None;monitors=report.get('loss_monitor_history',[])
    manifest=read(worker/'reports'/plan['next_stage']/'data_manifest.json') or {}
    rows=manifest.get('scenes',[]);new=completed-resumed if report else 0
    next_dataset=rows[new%len(rows)]['dataset_id'] if rows else None
    sleeping=child.get('identity_matches') and child.get('wait_channel')=='hrtimer_nanosleep'
    phase=('DELIBERATE_DUTY_CYCLE_SLEEP' if sleeping else 'TRAINING_COMPUTE_OR_DATA_LOAD') if report.get('status')=='RUNNING' else report.get('status','WAITING_FOR_TRAINING_REPORT')
    gpu=None;gpu_error=None
    if child.get('alive') and child.get('identity_matches'):
        try:
            measured=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=8)
            for line in measured.splitlines():
                fields=[value.strip() for value in line.split(',')]
                if len(fields)==2 and fields[0]==str(child['pid']):gpu=float(fields[1])
        except (subprocess.SubprocessError,ValueError,OSError) as error:gpu_error=repr(error)
    nonfinite=[]
    for sample in samples:
        for key in ('two_hop_loss_scaled','state_loss_scaled','repair_loss_scaled','gradient_norm_before_clip'):
            if key in sample and not math.isfinite(sample[key]):nonfinite.append({'update':sample['update'],'field':key})
    return {'observed_utc':utc(),'pipeline_status':journal.get('status'),'training_status':report.get('status'),
        'phase':phase,'completed_updates':completed,'inherited_updates':resumed,'new_optimizer_updates':new,
        'current_trial_optimizer_updates':report.get('current_trial_optimizer_updates',0),
        'restored_checkpoint_update':report.get('resumed_valid_updates'),'optimizer':report.get('optimizer'),
        'resource_budget':report.get('resource_budget'),'gradient_normalization':report.get('gradient_normalization','clip'),
        'early_contact_cpu_monitor':read(out/'early_contact_cpu_monitor.json'),
        'optimizer_schedule_source_step':report.get('optimizer_schedule',{}).get('source_step'),
        'datasets_per_course':len(rows),'completed_courses':new//len(rows) if rows else 0,
        'updates_into_current_course':new%len(rows) if rows else 0,'expected_next_dataset':next_dataset,
        'last_recorded_dataset':last['dataset'] if last else None,'last_recorded_sample_loss':last.get('two_hop_loss_scaled') if last else None,
        'last_sample_changed_weights':last.get('actual_max_gradient_scalar_changed') if last else None,
        'observed_contact_repair_calls':sum(hop.get('contact_repair_calls',0) for sample in samples for hop in sample.get('physical_rows',[])),
        'fixed_validation_count':len(monitors),'latest_fixed_validation_update':monitors[-1]['after_update'] if monitors else None,
        'loss_convergence':report.get('loss_convergence'),'selected_step':report.get('selected_step',0),
        'inference_exported':(Path(plan['root'])/'reports'/plan['next_stage']/'inference_checkpoint.json').exists(),
        'process_gpu_mib':gpu,'gpu_observation_error':gpu_error,
        'maximum_recorded_training_gpu_mib':max((s.get('observed_process_gpu_mib',0) for s in samples),default=0),
        'trainer':child,'pipeline_process':parent,'report_updated_unix':report_path.stat().st_mtime if report_path.exists() else None,
        'failure':report.get('failure') or journal.get('failure'),'nonfinite_logged_values':nonfinite,
        'scope':'Read-only live observations of this owned course. Different sample losses are not a convergence curve. Sleep is explicitly reported; long-step alerts request investigation, not automatic rejection or termination.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--poll-seconds',type=float,default=15);parser.add_argument('--review-after-seconds',type=float,default=900)
    parser.add_argument('--once',action='store_true');parser.add_argument('--wait-event-after',type=int)
    parser.add_argument('--wait-timeout-seconds',type=float,default=50);args=parser.parse_args()
    if args.poll_seconds<5 or args.review_after_seconds<60:parser.error('Use bounded low-frequency monitoring')
    plan=read(args.plan);out=Path(plan['report_directory']);events=out/'monitor_events.jsonl'
    if args.wait_event_after is not None:
        began=time.monotonic()
        important={'FIXED_VALIDATION_RECORDED','COURSE_FINISHED','TRAINING_FAILURE','PROCESS_EXITED_UNEXPECTEDLY',
            'GPU_BUDGET_EXCEEDED','NONFINITE_LOGGED_VALUES','LONG_STEP_REVIEW','NO_OBSERVED_ACTIVITY_REVIEW','PROCESS_IDENTITY_CHANGED','OPTIMIZER_SCHEDULE_CHANGED',
            'EARLY_CONTACT_CPU_VALIDATION_RECORDED','EARLY_CONTACT_CPU_REVIEW_FAILED'}
        while True:
            if events.exists():
                for line in events.read_text().splitlines():
                    item=json.loads(line)
                    if item['sequence']>args.wait_event_after and item['event'] in important:
                        print(json.dumps(item,ensure_ascii=False),flush=True);return
            if time.monotonic()-began>=args.wait_timeout_seconds:
                print(json.dumps({'status':'NO_NEW_IMPORTANT_EVENT'}),flush=True);return
            time.sleep(min(2,args.poll_seconds))
    if args.once:print(json.dumps(snapshot(plan),indent=2,ensure_ascii=False));return
    lock=(out/'monitor.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('An observer for this course is already running')
    prior_events=[json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    sequence=prior_events[-1]['sequence'] if prior_events else 0
    announced_schedules={item.get('optimizer_schedule_source_step') for item in prior_events if item['event']=='OPTIMIZER_SCHEDULE_CHANGED'}
    plan_sha=hashlib.sha256(args.plan.read_bytes()).hexdigest()
    atomic(out/'monitor_launch.json',{'pid':os.getpid(),'plan':str(args.plan.resolve()),'plan_sha256':plan_sha,
        'poll_seconds':args.poll_seconds,'review_after_seconds':args.review_after_seconds,'started_utc':utc(),
        'changes_training_state':False,'gpu_context_created':False})
    previous=None;progress_at=time.monotonic();activity_at=progress_at;last_poll=progress_at;active_step_seconds=0.;sent=set()
    def event(name,current,severity='info'):
        nonlocal sequence
        sequence+=1;item={'sequence':sequence,'event':name,'severity':severity,**current}
        with events.open('a') as stream:stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
        print(json.dumps({'event':name,'sequence':sequence,'completed_updates':current['completed_updates'],'phase':current['phase']}),flush=True)
    while True:
        current=snapshot(plan);now=time.monotonic()
        if previous is None:
            event('MONITOR_STARTED',current)
        else:
            if current['completed_updates']!=previous['completed_updates']:
                progress_at=activity_at=now;active_step_seconds=0.;sent.clear();event('OPTIMIZER_PROGRESS',current)
            elif current['phase']!='DELIBERATE_DUTY_CYCLE_SLEEP' and previous['phase']!='DELIBERATE_DUTY_CYCLE_SLEEP':
                active_step_seconds+=now-last_poll
            if current['fixed_validation_count']>previous['fixed_validation_count']:
                progress_at=now;sent.clear();event('FIXED_VALIDATION_RECORDED',current)
            if len((current.get('early_contact_cpu_monitor') or {}).get('completed',[]))>len((previous.get('early_contact_cpu_monitor') or {}).get('completed',[])):
                event('EARLY_CONTACT_CPU_VALIDATION_RECORDED',current)
            if current['trainer'].get('cpu_seconds',0)>previous['trainer'].get('cpu_seconds',0)+.05 or current['report_updated_unix']!=previous['report_updated_unix']:
                activity_at=now
            if current['phase']!=previous['phase']:activity_at=now
        if current['optimizer_schedule_source_step'] and current['optimizer_schedule_source_step'] not in announced_schedules:
            event('OPTIMIZER_SCHEDULE_CHANGED',current);announced_schedules.add(current['optimizer_schedule_source_step'])
        current.update(seconds_since_observed_optimizer_progress=round(now-progress_at,1),
            seconds_since_observed_process_activity=round(now-activity_at,1),
            active_compute_seconds_without_optimizer_progress=round(active_step_seconds,1),monitor_event_sequence=sequence)
        alerts=[]
        if current['failure'] or current['training_status']=='FAILED_WITH_RETAINED_WEIGHTS':alerts.append(('TRAINING_FAILURE','error'))
        if current['nonfinite_logged_values']:alerts.append(('NONFINITE_LOGGED_VALUES','error'))
        if (current.get('early_contact_cpu_monitor') or {}).get('failures'):alerts.append(('EARLY_CONTACT_CPU_REVIEW_FAILED','review'))
        process_limit=(current.get('resource_budget') or {}).get('process_gpu_gib',12)*1024
        if current['process_gpu_mib'] is not None and current['process_gpu_mib']>process_limit:alerts.append(('GPU_BUDGET_EXCEEDED','error'))
        if current['training_status']=='RUNNING':
            if current['trainer'].get('alive') and not current['trainer'].get('identity_matches'):alerts.append(('PROCESS_IDENTITY_CHANGED','error'))
            if not current['trainer'].get('alive') and now-activity_at>30:alerts.append(('PROCESS_EXITED_UNEXPECTEDLY','error'))
            if not current['pipeline_process'].get('alive') and now-activity_at>30:alerts.append(('PROCESS_EXITED_UNEXPECTEDLY','error'))
            if current['phase']!='DELIBERATE_DUTY_CYCLE_SLEEP' and active_step_seconds>args.review_after_seconds:
                alerts.append(('LONG_STEP_REVIEW','review'))
            if current['phase']!='DELIBERATE_DUTY_CYCLE_SLEEP' and now-activity_at>args.review_after_seconds:
                alerts.append(('NO_OBSERVED_ACTIVITY_REVIEW','review'))
        for name,severity in alerts:
            if name not in sent:event(name,current,severity);sent.add(name)
        current['active_alerts']=[name for name,_ in alerts]
        atomic(out/'monitor_latest.json',current)
        terminal=current['pipeline_status'] not in (None,'TRAINING_ONE_SHARED_MODEL_ALL69_DATASETS_WITH_FIXED_LOSS_MONITORS','EXPORTING_SELECTED_ALL69_SHARED_MODEL') and (
            current['pipeline_status'].startswith('JOINT_TRAINING_') or current['pipeline_status'].startswith('JOINT_ALL69_') or current['pipeline_status']=='JOINT_COURSE_FAILED_RETAIN_ACTUAL_EVIDENCE')
        if terminal:event('COURSE_FINISHED',current,'error' if current['failure'] else 'info');return
        previous=current;last_poll=now;time.sleep(args.poll_seconds)


if __name__=='__main__':main()
