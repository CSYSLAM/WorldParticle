"""Freeze an actual saved training prefix and continue its Adam/RNG with a new lr."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def read(path):return json.loads(Path(path).read_text())
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def write(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def owned(binding):
    base=Path('/proc')/str(binding['pid'])
    try:
        fields=base.joinpath('stat').read_text().rsplit(') ',1)[1].split()
        return fields[0]!='Z' and int(fields[19])==binding['start_ticks'] and base.joinpath('cwd').resolve()==Path(binding['cwd']) and base.joinpath('cmdline').read_bytes().decode().rstrip('\0').split('\0')==binding['argv']
    except (FileNotFoundError,ProcessLookupError):return False


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=read(args.plan);root=Path(plan['root']);old=Path(plan['source_worker']);worker=Path(plan['worker']);out=Path(plan['report_directory']);stage=plan['stage']
    lock=(out/'optimizer_schedule_handoff.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('An optimizer-schedule handoff is already waiting for this course')
    journal=out/'optimizer_transition_journal.json';state={'status':'WAITING_FOR_ACTUAL_SAVED_PREFIX','plan_sha256':digest(args.plan),'started_utc':utc()}
    def persist(status,**extra):state.update(status=status,observed_utc=utc(),**extra);write(journal,state)
    def cancelled(*unused):raise InterruptedError('Optimizer-schedule handoff cancelled; preserve or resume its source')
    signal.signal(signal.SIGTERM,cancelled)
    source_report=old/'reports'/stage/'training.json';source_manifest=old/'reports'/stage/'data_manifest.json'
    source_checkpoint=root/'checkpoints'/stage/'last.pt';bindings=plan['source_processes'];stopped=False;terminated=False;before=None;observer=None
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()!=plan['worker_commit']:raise ValueError('Frozen continuation worker changed')
    if plan['module_sha256']!={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}:raise ValueError('Continuation dynamics modules changed')
    if digest(plan['diagnostic_summary'])!=plan['diagnostic_summary_sha256']:raise ValueError('Learning-rate diagnostic evidence changed')
    import torch
    torch.set_num_threads(1)
    persist(state['status'])
    try:
        while True:
            if (out/'cancel_optimizer_schedule').exists():persist('OPTIMIZER_SCHEDULE_CANCELLED_BEFORE_SOURCE_STOP');return
            current=read(source_report)
            if current['status']!='RUNNING' or current['selected_step']:
                persist('SOURCE_FINISHED_OR_SELECTED_BEFORE_SCHEDULE_HANDOFF',source_status=current['status']);return
            if not all(owned(binding) for binding in bindings):raise ValueError('Source process identity changed')
            step=current['completed_updates']
            if step%10 or step<=plan['minimum_source_step'] or not source_checkpoint.exists():time.sleep(.25);continue
            if Path(f'/proc/{bindings[0]["pid"]}/wchan').read_text().strip()!='hrtimer_nanosleep':time.sleep(.25);continue
            checkpoint=torch.load(source_checkpoint,map_location='cpu',weights_only=True,mmap=True)
            if checkpoint['step']!=step:del checkpoint;time.sleep(.25);continue
            for binding in bindings:os.kill(binding['pid'],signal.SIGSTOP)
            stopped=True;frozen=read(source_report)
            if frozen['completed_updates']!=step:
                for binding in bindings:os.kill(binding['pid'],signal.SIGCONT)
                stopped=False;del checkpoint;time.sleep(.25);continue
            origin=frozen.get('joint_course_origin_updates',frozen['resumed_valid_updates'])
            if (step-origin)%len(read(source_manifest)['scenes'])==0 and frozen['loss_monitor_history'][-1]['after_update']!=step:
                for binding in bindings:os.kill(binding['pid'],signal.SIGCONT)
                stopped=False;del checkpoint;time.sleep(.25);continue
            break
        archive=out/f'optimizer_schedule_step_{step:06d}';archive.mkdir()
        before=source_report.read_bytes();(archive/'training_before_interrupt.json').write_bytes(before)
        (archive/'data_manifest.json').write_bytes(source_manifest.read_bytes())
        shutil.copyfile(source_checkpoint,archive/'last.pt')
        lowest=root/'checkpoints'/stage/'lowest_fixed_loss.pt'
        if lowest.exists():shutil.copyfile(lowest,archive/'lowest_fixed_loss.pt')
        frozen.update(status='INTERRUPTED_FOR_OPTIMIZER_SCHEDULE',optimizer_schedule_interruption={
            'step':step,'reason':plan['reason'],'controller_pid':os.getpid(),'all_recorded_updates_saved':True,'observed_utc':utc()})
        write(source_report,frozen);write(archive/'training_source_snapshot.json',frozen)
        schedule={'schema':'recorded_joint_optimizer_schedule_v1','source_step':step,
            'source_checkpoint_sha256':digest(archive/'last.pt'),'source_report_sha256':digest(archive/'training_source_snapshot.json'),
            'data_manifest_sha256':digest(source_manifest),'migration':{'parent_learning_rate':frozen['optimizer']['learning_rate'],
                'learning_rate':plan['learning_rate'],'reason':plan['reason']},'diagnostic_summary_sha256':plan['diagnostic_summary_sha256']}
        write(archive/'optimizer_schedule.json',schedule)
        from joint_resume import recorded_prefix
        recorded_prefix(checkpoint,frozen,read(source_manifest),schedule,checkpoint_sha=schedule['source_checkpoint_sha256'],
            report_sha=schedule['source_report_sha256'],manifest_sha=schedule['data_manifest_sha256'])
        for group in checkpoint['optimizer']['param_groups']:
            if group['lr']!=schedule['migration']['parent_learning_rate'] or group['eps']!=1e-12:raise ValueError('Source Adam policy changed')
        new_directory=worker/'reports'/stage;new_directory.mkdir(parents=True,exist_ok=True)
        (new_directory/'data_manifest.json').write_bytes(source_manifest.read_bytes())
        old_journal=read(out/'pipeline_journal.json');write(archive/'pipeline_journal.json',old_journal)
        (archive/'launch_reviewed.json').write_bytes((out/'launch_reviewed.json').read_bytes())
        argv=old_journal['current_child_argv'];new_argv=[];index=0
        while index<len(argv):
            if argv[index] in ('--extend-from','--extend-report'):index+=2;continue
            if argv[index]=='--learning-rate':new_argv.extend(['--learning-rate',str(plan['learning_rate'])]);index+=2;continue
            new_argv.append(argv[index]);index+=1
        new_argv.extend(['--resume-from',str(archive/'last.pt'),'--resume-report',str(archive/'training_source_snapshot.json'),
            '--resume-recorded-joint','--optimizer-schedule',str(archive/'optimizer_schedule.json')])
        active_plan={**read(plan['original_plan']),'worker':str(worker),'worker_commit':plan['worker_commit'],
            'coordinator_script':'run_recorded_joint_course.py','source_step':step,'course_origin':origin,
            'training_argv':new_argv,'optimizer_schedule':str(archive/'optimizer_schedule.json'),
            'module_sha256':plan['module_sha256'],'file_sha256':{str(path):digest(path) for path in
                [archive/'last.pt',archive/'training_source_snapshot.json',archive/'optimizer_schedule.json',new_directory/'data_manifest.json',
                 *[worker/'scripts'/name for name in ['train_normal_shared_648.py','joint_resume.py','run_recorded_joint_course.py']]]}}
        active_path=out/'plan_optimizer_schedule.json';write(active_path,active_plan)
        if (out/'monitor_launch.json').exists():
            observer=read(out/'monitor_launch.json');(archive/'monitor_launch.json').write_bytes((out/'monitor_launch.json').read_bytes())
            if Path(f'/proc/{observer["pid"]}/cmdline').exists() and b'watch_joint_training.py' in Path(f'/proc/{observer["pid"]}/cmdline').read_bytes():os.kill(observer['pid'],signal.SIGTERM)
        persist('EXACT_SOURCE_PREFIX_SAVED_READY_FOR_CONTINUATION',source_step=step,archive=str(archive))
        for binding in bindings:os.kill(binding['pid'],signal.SIGTERM);os.kill(binding['pid'],signal.SIGCONT)
        terminated=True
        deadline=time.monotonic()+10
        while any(owned(binding) for binding in bindings) and time.monotonic()<deadline:time.sleep(.1)
        for binding in bindings:
            if owned(binding):os.kill(binding['pid'],signal.SIGKILL)
        write(out/'launch_active.json',{'pid':os.getpid(),'cwd':str(worker),'argv':[sys.executable,'-u','-B','scripts/run_recorded_joint_course.py','--plan',str(active_path)],
            'plan_sha256':digest(active_path),'source_step':step,'observed_utc':utc()})
        persist('CONTINUING_SAVED_MODEL_ADAM_RNG_AND_FIXED_VALIDATION_HISTORY',source_step=step)
        os.chdir(worker);os.execv(sys.executable,[sys.executable,'-u','-B','scripts/run_recorded_joint_course.py','--plan',str(active_path)])
    except BaseException as error:
        if stopped and not terminated:
            if before is not None:source_report.write_bytes(before)
            for binding in bindings:
                if owned(binding):os.kill(binding['pid'],signal.SIGCONT)
        persist('OPTIMIZER_SCHEDULE_HANDOFF_FAILED_RETAIN_SOURCE_AND_EVIDENCE',failure=repr(error),source_terminated=terminated)
        raise


if __name__=='__main__':main()
