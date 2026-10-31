"""Serial full-duration evaluation of the one shared history checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_rod_history import DEMOS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/shared_cycle_v10.json')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_cycle_v10/shared_strict.pt')
    parser.add_argument('--include-legacy',action='store_true')
    parser.add_argument('--splits',nargs='+',choices=('train','validation','test'),default=['train','test'])
    args=parser.parse_args()
    config=json.loads(args.config.read_text());report_dir=ROOT/config['report_dir']
    manifest=json.loads((report_dir/'data_manifest.json').read_text());by_id={row['dataset_id']:row for row in manifest['scenes']}
    names=[demo+'/'+split for demo in DEMOS for split in args.splits]
    if args.include_legacy:names+=['cloth_train','softbody_train','stretch_train','rigid_train','replay_coupled/9','replay_legacy_plane/9']
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest();rows=[]
    for name in names:
        row=by_id[name];data=ROOT/row['path']
        if hashlib.sha256(data.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Reference episode changed')
        directory=report_dir/'suite'/name.replace('/','_');directory.mkdir(parents=True,exist_ok=True)
        report_path=directory/'evaluation.json'
        result=json.loads(report_path.read_text()) if report_path.exists() else {}
        if result.get('status')!='ROLLOUT_EXECUTED' or result.get('checkpoint_sha256')!=digest or result.get('reference_sha256')!=row['sha256']:
            command=[sys.executable,'-B',str(ROOT/'scripts/evaluate_official.py'),'--config',str(args.config),'--checkpoint',str(args.checkpoint),'--data',str(data),'--report',str(report_path),'--save']
            with (directory/'inference.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads(report_path.read_text())
            result['reference_sha256']=row['sha256']
            report_path.write_text(json.dumps(result,indent=2)+'\n')
        rows.append({'dataset_id':name,'reference_sha256':row['sha256'],'split':row['split'],'rollout':result['results'][0]})
        summary={'status':'RUNNING','checkpoint_sha256':digest,'same_checkpoint_all_cases':True,'cases':rows,'all_51_demo_acceptance':False}
        (report_dir/'suite/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        quality=max(obj['rmse_over_object_length'] for obj in rows[-1]['rollout']['objects'])
        print(name,'accepted',rows[-1]['rollout']['accepted'],'steps',rows[-1]['rollout']['completed_substeps'],'worst_position_rmse_over_object_length',quality,flush=True)
    summary['status']='ROLLOUTS_COMPLETE' if all(row['rollout']['accepted'] for row in rows) else 'FAIL'
    (report_dir/'suite/summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
