"""Hand one immutable course from a live development check to guarded training."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def process_identity(pid):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
        if stat[0]=='Z':return None
        return {'start_ticks':int(stat[19]),'argv':Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]}
    except FileNotFoundError:
        return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=json.loads(args.plan.read_text());worker=Path(plan['worker'])
    journal=Path(plan['journal']);manifest=worker/plan['manifest']
    script=worker/'scripts/train_normal_shared_648.py'
    if journal.exists():raise FileExistsError('Keep the previous handoff and job evidence immutable')
    result={'status':'WAITING_FOR_DEVELOPMENT_PROCESS','plan_sha256':digest(args.plan),
            'worker':str(worker),'worker_commit':plan['worker_commit'],
            'preflight_pid':plan['preflight_pid'],'new_optimizer_updates_at_handoff':0}
    def persist(status):
        result['status']=status;result['observed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        temp=journal.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(journal)
    def check_source():
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()==plan['worker_commit']
        assert digest(manifest)==plan['manifest_sha256'] and digest(script)==plan['training_script_sha256']
    check_source();persist(result['status'])
    try:
        while True:
            live=process_identity(plan['preflight_pid'])
            if live is None or live['start_ticks']!=plan['preflight_start_ticks']:break
            assert live['argv']==[arg.encode() for arg in plan['preflight_argv']], 'The observed process differs from the bound development command'
            time.sleep(5)
        check_source()
        proof_path=worker/plan['pretraining_report'];proof=json.loads(proof_path.read_text())
        assert proof['status']=='EFFECTIVE_RUNTIME_DEVELOPMENT_PASS' and proof['all_mobile_objects_within_existing_caps']
        assert proof['new_optimizer_updates']==proof['new_training_admissions']==proof['full_vbd_prediction_calls']==0
        assert proof['data_manifest_sha256']==digest(manifest) and proof['script_sha256']==digest(script)
        assert proof['module_sha256']=={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}
        assert all(obj['within_cap'] for case in proof['metrics'] for obj in case['objects'])
        argv=plan['training_argv']
        assert argv[:3]==[sys.executable,'-B','scripts/train_normal_shared_648.py']
        assert '--development-only' not in argv and argv==[arg for arg in plan['preflight_argv'] if arg!='--development-only']
        assert argv[argv.index('--gpu-memory-gib')+1]=='12' and float(argv[argv.index('--duty-cycle')+1])==.25
        assert not (manifest.parent/'training.json').exists(), 'An existing trial must not be restarted'
        result.update(pretraining_report_sha256=digest(proof_path),
                      checked_demos=len(proof['metrics']),checked_objects=sum(len(case['objects']) for case in proof['metrics']),
                      training_argv=argv,training_log=plan['training_log'])
        with Path(plan['training_log']).open('xb') as log:
            child=subprocess.Popen(argv,cwd=worker,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            result['training_pid']=child.pid;persist('TRAINING_STARTED_AFTER_DEVELOPMENT_PASS')
            while child.poll() is None:time.sleep(5)
        result['training_exit_code']=child.returncode
        training=json.loads((manifest.parent/'training.json').read_text())
        result.update(completed_updates=training['completed_updates'],selected_step=training['selected_step'],
                      training_report_sha256=digest(manifest.parent/'training.json'))
        persist('TRAINING_PRODUCER_TERMINAL')
        if child.returncode:raise SystemExit(child.returncode)
    except Exception as error:
        result['failure']=repr(error);persist('HANDOFF_OR_TRAINING_FAILED');raise


if __name__=='__main__':main()
