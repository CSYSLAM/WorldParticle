"""Extract native-conditioned A1/causal features with explicit scene splits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def check_query_count(path,expected):
    if expected is None:return
    import torch
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    actual=len(saved['samples'])
    if actual!=int(expected):raise ValueError(f'Cache query count mismatch: {path}: expected {expected}, actual {actual}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0');a=p.parse_args()
    course=json.loads(a.manifest.read_text());out=a.manifest.parent
    if not all(r.get('native_status')=='COMPLETE' for r in course['items']):raise ValueError('Complete native trajectories required')
    course['status']='EXTRACTING_PREFIXES'
    def save():a.manifest.write_text(json.dumps(course,indent=2)+'\n')
    save()
    for row in course['items']:
        reference=json.loads((Path(row['reference'])/'run.json').read_text())
        audit=Path(row.get('audit',out/'audits'/(row['id']+'.json')))
        if not reference.get('self_contact_enabled') or not audit.exists() or json.loads(audit.read_text())['status']!='PASS':
            raise ValueError('Cloth training requires enabled native self-contact and an independent crossing/task audit: '+row['id'])
        destination=Path(row.get('cache',out/'cache'/(row['id']+'.pt')));row['cache']=str(destination)
        if destination.exists():
            if row.get('cache_status')!='COMPLETE':raise ValueError('Unverified existing cache: '+row['id'])
            check_query_count(destination,row.get('expected_queries'))
            continue
        count=int(row.get('queries_per_window',8))
        if count<1:raise ValueError('Positive queries_per_window required')
        times=row.get('query_times_s')
        if times is None and row['case']=='cloth' and 'window_fractions' not in row:
            # Cover closure, table release and the entire lift transition,
            # rather than treating three isolated phases as full coverage.
            times=[.12+.16*i for i in range(12)]+[3.30,3.60]
        if times is not None:
            duration=float(reference['physical_seconds'])
            if not times or any(t<16/180 or t+count/180>duration for t in times):
                raise ValueError('Query times must fit their real causal warmup and native endpoints')
            fractions=[(float(t)-16/180)/duration for t in times]
        else:fractions=row.get('window_fractions',[.02,.35,.72])
        if row.get('expected_queries') is not None and len(fractions)*count!=int(row['expected_queries']):
            raise ValueError('Planned query count differs from the declared curriculum: '+row['id'])
        device=a.device
        command=[sys.executable,'-u','scripts/cache_continuous_grasp.py','--case',row['case'],
            '--reference',row['reference'],'--checkpoint',course['checkpoint'],'--output',str(destination),
            '--window-fractions',*[str(v) for v in fractions],'--queries-per-window',str(count),'--device',device]
        row.update(cache_command=command,cache_device=device)
        row['cache_status']='RUNNING';save();print('Cache',row['id'],row['split'],flush=True)
        log=out/'logs'/(row['id']+'_cache.log')
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as stream:code=subprocess.call(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if code:
            row['cache_status']='FAILED';save()
            raise RuntimeError('Prefix extraction failed; inspect '+str(log))
        try:check_query_count(destination,row.get('expected_queries'))
        except Exception:
            row['cache_status']='INVALID_QUERY_COUNT';save();raise
        row['cache_status']='COMPLETE';save()
    course['status']='CACHED';save()
    print('Saved',len(course['items']),'trajectory caches with whole-scene splits',flush=True)


if __name__=='__main__':main()
