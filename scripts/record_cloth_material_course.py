"""Generate the declared pure-VBD trajectories sequentially on one GPU."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    course=json.loads(a.manifest.read_text());out=a.manifest.parent;env=dict(os.environ,WP_VBD_NEWTON_ROOT=str(ROOT/'.local/newton_pinned_25298'))
    def save():a.manifest.write_text(json.dumps(course,indent=2)+'\n')
    course['status']='GENERATING_NATIVE';save()
    for row in course['items'][:a.limit]:
        destination=out/'native'/row['id'];row['reference']=str(destination)
        if destination.exists():
            r=json.loads((destination/'run.json').read_text())
            if r['status']!='COMPLETE' or not r['endpoint_audit']['valid']:raise ValueError('Existing unusable native case: '+row['id'])
            if row['case']=='twist' and not r.get('self_contact_enabled'):raise ValueError('Regenerate twist references with self-contact: '+row['id'])
            if row['case']=='cloth' and not r.get('self_contact_enabled'):raise ValueError('Regenerate grasp references with self-contact: '+row['id'])
            row['native_status']='COMPLETE';continue
        params=out/'parameters'/(row['id']+'.json');params.parent.mkdir(parents=True,exist_ok=True)
        params.write_text(json.dumps(row['parameters'],indent=2)+'\n')
        if row['case']=='twist':
            command=[sys.executable,'-u','scripts/run_cloth_twist.py','--mode','vbd','--parameters',str(params),
                '--output',str(destination),'--iterations',str(row.get('reference_iterations',course['iterations'])),'--refinement',str(course['refinement'])]
        else:
            command=[sys.executable,'-u','scripts/record_continuous_grasp_reference.py','--case','cloth',
                '--self-contact',
                '--source',course['grasp_source'],'--output',str(destination),
                '--iterations',str(row.get('reference_iterations',course['iterations'])),'--refinement',str(course['refinement'])]
            for key,value in row['parameters'].items():command+=['--'+key.replace('_','-'),str(value)]
        log=out/'logs'/(row['id']+'_native.log');log.parent.mkdir(parents=True,exist_ok=True)
        row['native_status']='RUNNING';save();print('Native',row['id'],flush=True)
        with log.open('w') as stream:code=subprocess.call(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        row['native_status']='COMPLETE' if code==0 else 'FAILED';save()
        if code:raise RuntimeError('Native case failed; inspect '+str(log))
        if row['case']=='twist':
            report=out/'audits'/(row['id']+'.json')
            audit=[sys.executable,'scripts/audit_cloth_twist.py','--recording',str(destination),'--report',str(report)]
            with log.open('a') as stream:code=subprocess.call(audit,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            row['native_audit']='PASS' if code==0 else 'FAIL';save()
            if code:raise RuntimeError('Native twist surface audit failed: '+str(report))
        else:
            import numpy as np
            from audit_cloth_twist import crossings
            r=json.loads((destination/'run.json').read_text())
            with np.load(destination/'trajectory.npz') as tape:
                x=tape['particle_position'];faces=tape['faces']
            worst=max(crossings(x[i].astype(float),faces)[1] for i in range(0,len(x),30))
            corner_lift=float(x[-1,r['corner_id'],2]-x[0,r['corner_id'],2]);clearance=float(x[-1,:,2].min()-.20-.0015)
            audit=dict(status='PASS' if worst<=.002 and corner_lift>.22 and clearance>.005 else 'FAIL',
                maximum_sampled_self_crossing_depth_m=worst,final_corner_lift_m=corner_lift,final_cloth_table_clearance_m=clearance,
                scope='Saved native outputs; sampled discrete crossings and authored lift. No dynamics or interpolation.')
            report=out/'audits'/(row['id']+'.json');report.parent.mkdir(parents=True,exist_ok=True);report.write_text(json.dumps(audit,indent=2)+'\n')
            row['native_audit']=audit['status'];save()
            if audit['status']!='PASS':raise RuntimeError('Native grasp reference failed: '+str(report))
    course['status']='NATIVE_COMPLETE' if all(r.get('native_status')=='COMPLETE' for r in course['items']) else 'NATIVE_PARTIAL';save()


if __name__=='__main__':main()
