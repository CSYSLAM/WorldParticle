"""Run a prepared local training/evaluation course with durable progress.

Commands are argv arrays in the user's prepared job manifest, never shell
strings. A STOP file interrupts this job's process group only. This runner
does not automatically retry failures or change a declared training budget.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def atomic_json(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.job.read_text());folder=args.job.resolve().parent
    lock=(folder/'runner.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    environment=dict(os.environ,**manifest.get('env',{}))
    progress=dict(status='STARTING',runner_pid=os.getpid(),started_unix=time.time(),job=str(args.job.resolve()))
    path=folder/'status.json';atomic_json(path,progress)
    interrupted=False
    def interrupt(signum,frame):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    for stage in manifest['stages']:
        if interrupted or (folder/'STOP').exists():
            progress.update(status='STOPPED_BY_USER',finished_unix=time.time());atomic_json(path,progress);return
        command=stage['command']
        if not isinstance(command,list) or not all(isinstance(s,str) for s in command):raise ValueError('Stage command must be a literal argv array')
        with (folder/(stage['name']+'.log')).open('a') as log:
            child=subprocess.Popen(command,cwd=manifest['cwd'],env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            progress.update(status='RUNNING',stage=stage['name'],stage_started_unix=time.time(),child_pid=child.pid)
            while child.poll() is None:
                directory=Path(stage.get('progress_directory',manifest['training_directory']))
                heartbeat=directory/stage.get('progress_file','heartbeat.json')
                if heartbeat.exists():
                    try:progress['training']=json.loads(heartbeat.read_text())
                    except json.JSONDecodeError:pass
                progress['updated_unix']=time.time();atomic_json(path,progress)
                if interrupted or (folder/'STOP').exists():
                    os.killpg(child.pid,signal.SIGINT)
                    progress.update(status='STOPPING_BY_USER');atomic_json(path,progress)
                    child.wait()
                    progress.update(status='STOPPED_BY_USER',finished_unix=time.time());atomic_json(path,progress);return
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:pass
            progress.setdefault('completed_stages',[]).append(dict(name=stage['name'],returncode=child.returncode))
            if child.returncode:
                progress.update(status='FAILED',failure_stage=stage['name'],returncode=child.returncode,finished_unix=time.time())
                recovery=Path(manifest['training_directory'])/'recovery.pt'
                progress['recovery_checkpoint']=str(recovery) if recovery.exists() else None
                atomic_json(path,progress);raise SystemExit(child.returncode if child.returncode>0 else 1)
    report=json.loads((Path(manifest['training_directory'])/'training.json').read_text())
    if report['status']!='COMPLETED' or report.get('completed_epochs')!=manifest['epochs']:
        progress.update(status='FAILED',failure='The requested complete epoch count was not reached',finished_unix=time.time())
        atomic_json(path,progress);raise SystemExit(1)
    reviews=[json.loads(Path(p).read_text()) for p in manifest.get('evaluation_reviews',[])]
    passed=all(r.get('status')=='AUTOMATED_TASKS_PASS_REQUIRES_VISUAL_REVIEW' for r in reviews)
    progress.update(status='COMPLETED_REQUIRES_VISUAL_REVIEW' if passed else 'TRAINED_WITH_EVALUATION_FAILURES',
                    finished_unix=time.time(),completed_epochs=report['completed_epochs'],selected_update=report.get('selected_update'))
    atomic_json(path,progress)


if __name__=='__main__':main()
