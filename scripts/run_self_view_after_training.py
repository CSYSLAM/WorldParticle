"""Run a frozen zero-update diagnostic after a bound owned training job exits."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def identity(pid):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
        if stat[0]=='Z':return None
        return {'start_ticks':int(stat[19]),'argv':[v.decode() for v in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]]}
    except FileNotFoundError:return None


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=json.loads(args.plan.read_text());journal=Path(plan['journal']);worker=Path(plan['worker'])
    if journal.exists():raise FileExistsError('Preserve earlier handoff evidence')
    result={'status':'WAITING_FOR_BOUND_TRAINING_PROCESS','plan_sha256':sha(args.plan),
            'worker_commit':plan['worker_commit'],'watched_pid':plan['watched_pid'],'new_optimizer_updates':0,'new_training_admissions':0}
    def persist(status):
        result.update(status=status,observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        temporary=journal.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(journal)
    def check_source():
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()==plan['worker_commit']
        assert all(sha(path)==digest for path,digest in plan['bound_file_sha256'].items())
    check_source()
    assert not any(Path(p).exists() for p in plan['new_output_paths']), 'Never restart an existing diagnostic'
    persist(result['status'])
    try:
        while True:
            live=identity(plan['watched_pid'])
            if live is None or live['start_ticks']!=plan['watched_identity']['start_ticks']:break
            assert live==plan['watched_identity'],'The observed owned training command changed'
            time.sleep(5)
        training=json.loads(Path(plan['training_report']).read_text())
        assert training['status']=='TRAINING_COMPLETED' and training['completed_updates']==plan['expected_completed_updates']
        assert training['source_git_commit']==plan['training_source_commit']
        check_source()
        assert not any(Path(p).exists() for p in plan['new_output_paths'])
        argv=plan['argv'];split=argv.index('--');check=argv[split+1:]
        assert check[check.index('--device')+1]=='cuda:0'
        assert float(check[check.index('--gpu-memory-gib')+1])==12.
        assert float(check[check.index('--duty-cycle')+1])==.25
        assert '--profile-optimizer-step' not in check and '--train-shared-backbone' in check
        assert check[check.index('--horizon')+1]=='2'
        result.update(training_terminal_report_sha256=sha(plan['training_report']),training_selected_step=training['selected_step'],argv=argv)
        with Path(plan['log']).open('xb') as log:
            child=subprocess.Popen(argv,cwd=worker,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            result['diagnostic_guard_pid']=child.pid;persist('CUDA_DIAGNOSTIC_STARTED_AFTER_TRAINING_EXIT')
            while child.poll() is None:time.sleep(5)
        profile=json.loads(Path(plan['profile']).read_text())
        result.update(guard_exit_code=child.returncode,diagnostic_exit_code=profile['child_exit_code'],profile_sha256=sha(plan['profile']))
        passed=False
        if Path(plan['model_report']).exists():
            report=json.loads(Path(plan['model_report']).read_text());result['model_report_status']=report['status'];result['model_report_sha256']=sha(plan['model_report'])
            passed=report['status']=='PASS' and report['new_optimizer_updates']==0 and report['full_vbd_prediction_calls']==0
        persist('ZERO_UPDATE_WINDOW_CHECK_PASSED' if passed and child.returncode==profile['child_exit_code']==0 else 'ZERO_UPDATE_WINDOW_CHECK_FAILED_RETAINED_EVIDENCE')
    except Exception as error:
        result['failure']=repr(error);persist('DIAGNOSTIC_HANDOFF_REFUSED_OR_FAILED');raise


if __name__=='__main__':main()
