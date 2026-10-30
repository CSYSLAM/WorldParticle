"""Resumable serial validation of the admitted official demos and old replay."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
CASES=['cloth_train','softbody_train','stretch_train','rigid_train','replay_coupled/9','replay_legacy_plane/9']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/shared_official_validated_candidate.json');p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_official_transport_v8/shared_strict.pt');a=p.parse_args()
    config=json.loads(a.config.read_text());report_dir=ROOT/config['report_dir'];directory=report_dir/'suite';directory.mkdir(exist_ok=True)
    manifest=json.loads((report_dir/'data_manifest.json').read_text());by_name={r['dataset_id']:r for r in manifest['scenes']}
    digest=sha(a.checkpoint);cases=[]
    for name in CASES:
        source=by_name[name];path=ROOT/source['path']
        if sha(path)!=source['sha256']:raise RuntimeError(f'Reference changed: {name}')
        destination=directory/name.replace('/','_');destination.mkdir(exist_ok=True);report=destination/'evaluation.json'
        cached=json.loads(report.read_text()) if report.exists() else {}
        valid=cached.get('status')=='ROLLOUT_EXECUTED' and cached.get('checkpoint_sha256')==digest
        if valid:
            for row in cached['results']:
                prediction=Path(row['prediction_path']);valid=valid and prediction.exists() and sha(prediction)==row['prediction_sha256']
        if not valid:
            # No concurrent reference job is launched by this runner. Wait
            # for enough free memory if another application is using the GPU.
            start=time.monotonic()
            while True:
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if free>=8000:break
                if time.monotonic()-start>600:raise RuntimeError('GPU memory remains busy; completed suite rows are preserved')
                time.sleep(5)
            command=[sys.executable,str(ROOT/'scripts/evaluate_official.py'),'--config',str(a.config),'--checkpoint',str(a.checkpoint),'--data',str(path),'--report',str(report),'--save']
            with (destination/'inference.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            cached=json.loads(report.read_text())
        row=cached['results'][0];check=None
        if source.get('demo'):
            check_path=ROOT/'reports/official_demos/prediction_final'/(source['demo']+'.json')
            check=json.loads(check_path.read_text()) if check_path.exists() else {}
            if check.get('prediction_sha256')!=row['prediction_sha256']:
                command=['uv','run','--no-sync','--offline','--project','/home/oem/code/engine/newton','python',str(ROOT/'scripts/check_official_teacher_final.py'),'--data',str(path),'--prediction',row['prediction_path']]
                with (destination/'original_final_check.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                check=json.loads(check_path.read_text())
        cases.append({'dataset_id':name,'reference_sha256':source['sha256'],'rollout':row,'original_test_final':check})
        summary={'status':'RUNNING','checkpoint_sha256':digest,'cases':cases,'all_51_demo_acceptance':False,'scope':'Default authored assets/parameters (training cases) plus two prior held-out mixed cases. Autonomous rollout, not an unseen-asset claim.'}
        (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(name,'accepted',row['accepted'],'original_final',check and check['status'],flush=True)
    summary.update(status='ROLLOUTS_COMPLETE' if all(r['rollout']['accepted'] for r in cases) else 'FAIL',original_final_tests_pass=all(r['original_test_final']['status']=='PASS' for r in cases if r['original_test_final']))
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
