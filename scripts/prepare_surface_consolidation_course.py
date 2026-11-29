"""Current-prefix native grasp/bag data for frozen-base surface consolidation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--bag-prefixes',type=Path,required=True)
    p.add_argument('--bag-reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=a.resume)
    report=dict(status='RUNNING',checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=digest(a.checkpoint),jobs=[])
    def save():(a.output/'course.json').write_text(json.dumps(report,indent=2)+'\n')
    source=json.loads((ROOT/'outputs/cloth_v46/course/manifest.json').read_text())
    jobs=[dict(name='bag_own',group='bag',split='by_actual_time',file='bag_own_native.pt',command=[
        'scripts/label_grasp_prefixes.py','--prefixes',str(a.bag_prefixes.resolve()),
        '--iterations','60','--refinement','4','--mimic-final-only','--skip-invalid'])]
    jobs.append(dict(name='bag_continuous',group='bag',split='by_actual_time',file='bag_continuous.pt',command=[
        'scripts/cache_continuous_grasp.py','--case','w1','--reference',str(a.bag_reference.resolve())]))
    for row in source['items']:
        if row['case']=='cloth':
            jobs.append(dict(name=row['id'],group='grasp',split='development' if row['split']=='validation' else 'training',
                file=row['id']+'.pt',command=['scripts/cache_continuous_grasp.py','--case','cloth','--reference',str((ROOT/row['reference']).resolve())]))
    env=dict(os.environ,WP_VBD_NEWTON_ROOT=str(ROOT/'.local/newton_pinned_25298'))
    for job in jobs:
        target=a.output/job['file']
        command=[sys.executable,'-u',*job['command'],'--output',str(target.resolve()),'--device','cuda:0']
        if job['name']!='bag_own':command+=['--checkpoint',str(a.checkpoint.resolve()),'--window-fractions','0','.12','.28','.5','.7','.87',
            '--queries-per-window','4','--cold-start-queries','4']
        identity=hashlib.sha256(json.dumps(command).encode()+report['checkpoint_sha256'].encode()).hexdigest()
        row={**job,'command':command,'recipe_sha256':identity,'status':'RUNNING'}
        report['jobs'].append(row);save()
        receipt=target.with_suffix('.receipt.json')
        if a.resume and receipt.exists():
            previous=json.loads(receipt.read_text())
            if previous['recipe_sha256']!=identity or previous['file_sha256']!=digest(target):
                raise ValueError('Existing source cache identity differs: '+str(target))
            row.update(status='COMPLETE',file_sha256=previous['file_sha256']);save();continue
        print('START',job['name'],flush=True)
        with (a.output/(job['name']+'.log')).open('w') as log:
            code=subprocess.call(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        row['exit_code']=code
        if code:
            row['status']='FAILED';report['status']='FAILED_STAGE';save()
            raise RuntimeError('Native course stage failed: '+job['name'])
        row.update(status='COMPLETE',file_sha256=digest(target))
        receipt.write_text(json.dumps(dict(recipe_sha256=identity,file_sha256=row['file_sha256']),indent=2)+'\n')
        save();print('COMPLETE',job['name'],flush=True)
    report['status']='COMPLETE'
    save()


if __name__=='__main__':main()
