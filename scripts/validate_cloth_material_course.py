"""Run full grasp/twist tasks with explicit source/material split labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--render',action='store_true')
    p.add_argument('--grasp-source-id',help='Explicit course material/source, including a training-material demonstration; default is the held-out material')
    a=p.parse_args()
    course=json.loads(a.manifest.read_text());out=a.output
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,WP_VBD_NEWTON_ROOT=str(ROOT/'.local/newton_pinned_25298'),WP_VBD_STATE_RESIDENCY='native')
    cpu_env=dict(env,CUDA_VISIBLE_DEVICES='',PYGLET_HEADLESS='1',EGL_PLATFORM='surfaceless')
    grasp=next(r for r in course['items'] if r['case']=='cloth' and
        (r['id']==a.grasp_source_id if a.grasp_source_id else r['split']=='validation'))
    twist=next(r for r in course['items'] if r['case']=='twist' and r['split']=='validation')
    params=out/'twist_parameters.json';params.write_text(json.dumps(twist['parameters'],indent=2)+'\n')
    cases=[dict(name='grasp',source=grasp,runner='scripts/run_franka_cloth_corner.py',arguments=[
        '--device','cuda:0','--frames','240','--substeps','3','--grasp-style','overhead','--fold-profile','edge',
        '--cloth-resolution','16','--rest-shape','flat','--self-contact','--record-substeps','--execution-policy','assembly',
        *[s for k,v in grasp['parameters'].items() for s in ('--'+k.replace('_','-'),str(v))]],
        audit='scripts/audit_franka_cloth_corner.py',renderer='scripts/render_franka_cloth_corner.py'),
        dict(name='twist',source=twist,runner='scripts/run_cloth_twist.py',arguments=['--mode','model','--parameters',str(params),'--self-contact'],
        audit='scripts/audit_cloth_twist.py',renderer='scripts/render_cloth_twist.py')]
    report=dict(status='RUNNING',checkpoint=str(a.checkpoint),cases=[])
    def save():(out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    def offline(row,recording,index):
        audit=out/(row['name']+'_audit.json')
        command=[sys.executable,row['audit'],'--recording',str(recording),'--reference',row['source']['reference'],'--report',str(audit)]
        with (out/(row['name']+'_audit.log')).open('w') as f:code=subprocess.call(command,cwd=ROOT,env=cpu_env,stdout=f,stderr=subprocess.STDOUT)
        audit_result=json.loads(audit.read_text()) if audit.exists() else {}
        result=dict(status='PASS' if code==0 and audit_result.get('status')=='PASS' else 'FAILED_AUDIT',audit=str(audit))
        if a.render:
            video=out/'videos'/f'{index:02d}_{row["name"]}.mp4'
            command=[sys.executable,row['renderer'],'--recording',str(recording),'--output',str(video)]
            with (out/(row['name']+'_render.log')).open('w') as f:code=subprocess.call(command,cwd=ROOT,env=cpu_env,stdout=f,stderr=subprocess.STDOUT)
            result.update(video=str(video),render_exit_code=code)
            if code and result['status']=='PASS':result['status']='FAILED_RENDER'
        return result
    # Saved-state CPU auditing/rendering can overlap the next GPU scene.
    # Only the main thread updates the summary; GPU jobs remain sequential.
    pool=ThreadPoolExecutor(max_workers=2);pending=[]
    for index,row in enumerate(cases,1):
        recording=out/'recordings'/row['name'];log=out/(row['name']+'.log')
        command=[sys.executable,'-u',row['runner'],'--checkpoint',str(a.checkpoint),'--output',str(recording),*row['arguments']]
        print('Validate',row['name'],flush=True)
        with log.open('w') as f:code=subprocess.call(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        result=dict(name=row['name'],recording=str(recording),inference_exit_code=code,
            source_id=row['source']['id'],source_split=row['source']['split'])
        run_path=recording/'run.json'
        run=json.loads(run_path.read_text()) if run_path.exists() else {}
        if code or run.get('status')!='COMPLETE':
            result['status']='FAILED_INFERENCE';report['cases'].append(result);save();continue
        result['status']='OFFLINE_CHECKING'
        pending.append((result,pool.submit(offline,row,recording,index)))
        report['cases'].append(result);save()
    for result,future in pending:
        result.update(future.result());save()
    pool.shutdown(wait=True)
    report['status']='PASS' if all(r['status']=='PASS' for r in report['cases']) else 'NEEDS_OPTIMIZATION';save()
    print(json.dumps(report,indent=2))
    if report['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
