"""Run one frozen CUDA probe only after bound producers really exit."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
        if fields[0]=='Z':return None
        return {'start_ticks':int(fields[19]),'argv':[v.decode() for v in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if v]}
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=json.loads(args.plan.read_text());worker=Path(plan['worker']);journal=Path(plan['journal'])
    if journal.exists():raise FileExistsError('Do not restart an earlier queued diagnostic')
    state={'status':'WAITING_FOR_BOUND_PRODUCERS','plan_sha256':digest(args.plan),'new_optimizer_updates':0,'new_training_admissions':0}
    def persist(status):
        state['status']=status;state['observed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        temp=journal.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(journal)
    def check_source():
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()==plan['worker_commit']
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=plan['newton_root'],text=True).strip()==plan['newton_commit']
        assert subprocess.run(['git','diff','--quiet'],cwd=plan['newton_root']).returncode==0
        assert plan['module_sha256']=={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}
        for path,expected in plan['file_sha256'].items():assert digest(path)==expected,path
    def own_cuda_processes():
        result=[]
        names={'train_normal_shared_648.py','verify_self_contact_training_view.py','verify_rod_contact_training_view.py','run_rod_contact_live.py','run_general_joint_live.py'}
        for process in Path('/proc').iterdir():
            if not process.name.isdigit():continue
            live=identity(int(process.name))
            if not live:continue
            argv=live['argv'];scripts={Path(a).name for a in argv if a.endswith('.py')}
            if not names&scripts:continue
            try:cwd=Path(f'/proc/{process.name}/cwd').resolve()
            except (FileNotFoundError,ProcessLookupError,PermissionError):continue
            if not cwd.is_relative_to(Path(plan['root'])):continue
            device=argv[argv.index('--device')+1] if '--device' in argv else ('cuda:0' if 'train_normal_shared_648.py' in scripts else 'cpu')
            if device.startswith('cuda'):result.append(int(process.name))
        return result
    check_source();persist(state['status'])
    try:
        while True:
            running=[]
            for bound in plan['wait_processes']:
                live=identity(bound['pid'])
                if live is not None and live['start_ticks']==bound['identity']['start_ticks']:
                    assert live==bound['identity'],'Bound producer command changed';running.append(bound['pid'])
            if not running:break
            time.sleep(5)
        with Path(plan['gpu_ownership_lock']).open('a') as ownership:
            while True:
                try:fcntl.flock(ownership,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:time.sleep(5)
            while own_cuda_processes():time.sleep(5)
            check_source()
            argv=plan['argv'];assert argv[:3]==[sys.executable,'-u','-B']
            child_argv=plan['probe_argv']
            assert child_argv[child_argv.index('--device')+1]=='cuda:0'
            assert child_argv[child_argv.index('--gpu-memory-gib')+1]=='12'
            assert float(child_argv[child_argv.index('--duty-cycle')+1])==.25
            assert not Path(plan['probe_report']).exists() and not Path(plan['profile_report']).exists()
            with Path(plan['driver_log']).open('xb') as log:
                child=subprocess.Popen(argv,cwd=worker,env={**os.environ,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'},
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                state['profile_pid']=child.pid;persist('FROZEN_CUDA_PROBE_STARTED_AFTER_BOUND_PRODUCERS')
                while child.poll() is None:time.sleep(5)
            profile=json.loads(Path(plan['profile_report']).read_text());assert profile['child_argv']==child_argv
            state.update(profile_exit_code=child.returncode,probe_exit_code=profile['child_exit_code'],profile_report_sha256=digest(plan['profile_report']))
            if Path(plan['probe_report']).exists():
                proof=json.loads(Path(plan['probe_report']).read_text());state.update(probe_status=proof['status'],probe_report_sha256=digest(plan['probe_report']))
            persist('QUEUED_CUDA_PROBE_TERMINAL')
    except Exception as error:
        state['failure']=repr(error);persist('QUEUED_PROBE_FAILED_NO_TRAINING');raise


if __name__=='__main__':main()
