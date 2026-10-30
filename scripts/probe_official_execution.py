"""Execute original captured demos and retain raw frame reference snippets.

These snippets audit the remaining candidates and their controllers. They are
NOT admitted training data: frame labels cannot replace physical substeps or
the ALM/Dahl/history state required by a new dynamics operator.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
NEWTON=Path('/home/oem/code/engine/newton')


def worker(args):
    import numpy as np
    import warp as wp
    import newton
    from wp_vbd.official import make_example
    from importlib.metadata import version
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    report={'id':args.worker,'status':'RUNNING','frames_requested':args.frames,'frames_completed':0,'training_admission':False}
    report['environment']={'python':sys.executable,'warp':wp.__version__,'mujoco':version('mujoco'),'mujoco_warp':version('mujoco-warp'),'overrides':os.environ.get('WP_OFFICIAL_REFERENCE_OVERRIDE'),'pid':os.getpid()}
    output=ROOT/'reports/official_demos/execution';output.mkdir(exist_ok=True)
    history=[]
    try:
        example,solvers,arguments=make_example(args.worker,reference=True,allow_capture=not args.eager,preserve_defaults=True)
        report.update(arguments=arguments,vbd_instances=len(solvers),capture_preserved=not args.eager,vbd_determinism='RUN_TO_RUN')
        if not solvers:raise ValueError('No VBD instance in the selected path')
        def snapshot():
            result={}
            for name,value in vars(example).items():
                if isinstance(value,newton.State):
                    for field in ('particle_q','particle_qd','particle_f','body_q','body_qd','body_f','joint_q','joint_qd'):
                        array=getattr(value,field,None)
                        if array is not None and array.size:result[name+'__'+field]=array.numpy().copy()
            if not result:raise ValueError('The public frame state needs a dedicated adapter')
            if not all(np.isfinite(value).all() for value in result.values()):raise ValueError('The original reference produced nonfinite frame state')
            return result
        history.append(snapshot())
        for frame in range(args.frames):
            example.step();history.append(snapshot());report['frames_completed']=frame+1
        report['status']='RAW_FRAME_REFERENCE_READY'
        report['timing']={key:float(getattr(example,key)) for key in ('frame_dt','sim_dt','sim_time','sim_substeps') if hasattr(example,key)}
    except Exception as error:report.update(status='EXECUTION_BLOCKED',error=str(error),traceback=traceback.format_exc())
    if history:
        directory=ROOT/'.local/official_reference_snippets';directory.mkdir(exist_ok=True)
        data=directory/(args.worker+'.npz')
        arrays={key:np.stack([state[key] for state in history]) for key in history[0]}
        np.savez_compressed(data,**arrays,metadata=np.asarray(json.dumps(report)))
        report.update(path=str(data.relative_to(ROOT)),sha256=hashlib.sha256(data.read_bytes()).hexdigest(),state_fields={key:list(value.shape) for key,value in arrays.items()})
    report['scope']='Original Example.step and controller; capture/eager execution is recorded explicitly. Frame-only audit, NOT new-model training or acceptance.'
    report['missing_for_training']=['physical-substep control and state adapter','full auxiliary history where required','verified new-model physical operators']
    (output/(args.worker+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(args.worker,report['status'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker');p.add_argument('--frames',type=int,default=10);p.add_argument('--timeout',type=int,default=120);p.add_argument('--only',nargs='*');p.add_argument('--overrides',type=Path);p.add_argument('--eager',action='store_true');a=p.parse_args()
    if a.worker:return worker(a)
    identifiers=[row['id'] for row in json.loads((ROOT/'configs/vbd_demo_inventory.json').read_text())['examples']]
    if a.only:identifiers=[identifier for identifier in identifiers if identifier in a.only]
    output=ROOT/'reports/official_demos/execution';output.mkdir(exist_ok=True)
    environment=os.environ.copy()
    if a.overrides:
        override=str(a.overrides.resolve());environment['PYTHONPATH']=override+(os.pathsep+environment['PYTHONPATH'] if environment.get('PYTHONPATH') else '')
        environment['WP_OFFICIAL_REFERENCE_OVERRIDE']=override
    for identifier in identifiers:
        path=output/(identifier+'.json')
        if path.exists() and json.loads(path.read_text())['status']=='RAW_FRAME_REFERENCE_READY':continue
        command=['uv','run','--no-sync','--offline','--project',str(NEWTON),'python',str(Path(__file__).resolve()),'--worker',identifier,'--frames',str(a.frames)]
        if a.eager:command.append('--eager')
        with (output/(identifier+'.log')).open('w') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=environment)
            try:process.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=10)
                path.write_text(json.dumps({'id':identifier,'status':'EXECUTION_TIMEOUT','timeout_seconds':a.timeout,'training_admission':False},indent=2)+'\n')
        if not path.exists():path.write_text(json.dumps({'id':identifier,'status':'WORKER_FAILED','training_admission':False},indent=2)+'\n')
        result=json.loads(path.read_text());print(identifier,result['status'],flush=True)
    results=[json.loads((output/(identifier+'.json')).read_text()) for identifier in identifiers]
    summary={'candidate_count':len(identifiers),'ready':sum(row['status']=='RAW_FRAME_REFERENCE_READY' for row in results),'results':results,'scope':'Execution audit and raw snippets only; no automatic training admission'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
