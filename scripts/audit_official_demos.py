"""Inventory requirements and construct every VBD candidate in isolated workers."""

import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def static_requirements(row,newton_root):
    source=newton_root/row['source'];text=source.read_text();tree=ast.parse(text)
    solver_calls=[];builders=[];control=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            name=ast.unparse(node.func)
            if name.endswith('SolverVBD'):solver_calls.append({k.arg:ast.unparse(k.value) for k in node.keywords})
            if '.add_' in name:builders.append(name.rsplit('.',1)[-1])
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ('step','simulate','_apply_stretch_ramp','_update_tip_wrench'):control.append(node.name)
    features=[]
    if any(c.get('particle_enable_self_contact') not in (None,'False') for c in solver_calls):features.append('particle_self_contact')
    if any(c.get('rigid_contact_history') not in (None,'False') for c in solver_calls):features.append('friction_history')
    if 'dahl' in text.lower() or 'hysteresis' in row['id']:features.append('material_history')
    if row['category']=='multiphysics' or 'integrate_with_external_rigid_solver=True' in text.replace(' ',''):features.append('solver_coupling')
    if any(name in text for name in ('SolverMuJoCo','mujoco')):features.append('optional_mujoco')
    if any(name in text for name in ('tri_kd','k_damp','edge_kd')):features.append('material_damping_requires_runtime_check')
    features.append('default_rigid_alm_requires_runtime_check')
    return {'id':row['id'],'source':row['source'],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'solver_kwargs_expressions':solver_calls,'builder_calls':sorted(set(builders)),'control_methods':control,'requirements':features,'runtime_status':'NOT_PROBED','training_status':'NOT_INGESTED','acceptance_status':'NOT_RUN'}


def worker(args):
    path=ROOT/'reports/official_demos'/f'{args.worker}.json';path.parent.mkdir(parents=True,exist_ok=True)
    report={'id':args.worker,'status':'CONSTRUCTING','teacher_frames_run':0}
    try:
        import numpy as np
        import warp as wp
        wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
        from wp_vbd.official import make_example
        example,solvers,arguments=make_example(args.worker)
        report['arguments']=arguments;report['vbd_solver_count']=len(solvers)
        report['solvers']=[]
        for solver,values in solvers:
            model=solver.model
            entry={'counts':{key:int(getattr(model,key,0)) for key in ('particle_count','body_count','joint_count','tet_count','tri_count','edge_count','shape_count','attachment_particle_body_count')},'configuration':{k:v if isinstance(v,(str,int,float,bool,type(None))) else str(v) for k,v in values.items()}}
            for key in ('tet_materials','tri_materials','edge_bending_properties'):
                value=getattr(model,key,None)
                if value is not None and value.size:entry[key+'_minmax']=[value.numpy().min(axis=0).tolist(),value.numpy().max(axis=0).tolist()]
            if model.joint_count:entry['joint_type_counts']={str(int(k)):int(v) for k,v in zip(*np.unique(model.joint_type.numpy(),return_counts=True))}
            report['solvers'].append(entry)
        report['timing']={key:float(getattr(example,key)) for key in ('fps','frame_dt','sim_dt','sim_substeps') if hasattr(example,key)}
        report['status']='CONSTRUCTED' if solvers else 'NO_VBD_IN_SELECTED_PATH'
        report['scope']='Original constructor and solver settings; example capture disabled for this construction-only audit. No trajectory or model acceptance claim.'
    except Exception as error:
        report.update(status='CONSTRUCTION_BLOCKED',error=str(error),traceback=traceback.format_exc())
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker');parser.add_argument('--probe',nargs='*');parser.add_argument('--timeout',type=int,default=75)
    args=parser.parse_args()
    if args.worker:return worker(args)
    inventory=json.loads((ROOT/'configs/vbd_demo_inventory.json').read_text());newton_root=Path(inventory['newton_root'])
    rows=[static_requirements(row,newton_root) for row in inventory['examples']]
    report={'newton_sha':inventory['newton_sha'],'candidate_count':len(rows),'examples':rows}
    output=ROOT/'reports/official_demos';output.mkdir(exist_ok=True)
    if (output/'coverage.json').exists():
        previous=json.loads((output/'coverage.json').read_text())
        if previous.get('newton_sha')==report['newton_sha']:
            saved={row['id']:row for row in previous['examples']}
            for row in rows:
                for key in ('training_status','acceptance_status','datasets','missing_operators','reference_execution_status','reference_frames'):
                    if key in saved.get(row['id'],{}):row[key]=saved[row['id']][key]
    for row in rows:
        existing=output/(row['id']+'.json')
        if existing.exists():row['runtime_status']=json.loads(existing.read_text())['status']
    (output/'coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    selection=[row['id'] for row in rows] if args.probe==[] else args.probe or []
    for identifier in selection:
        with (output/(identifier+'.log')).open('w') as log:
            command=['uv','run','--no-sync','--offline','--project',str(newton_root),'python',str(Path(__file__).resolve()),'--worker',identifier]
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
            try:process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=10)
                (output/(identifier+'.json')).write_text(json.dumps({'id':identifier,'status':'CONSTRUCTION_TIMEOUT','timeout_seconds':args.timeout},indent=2)+'\n')
        p=output/(identifier+'.json')
        state=json.loads(p.read_text()) if p.exists() else {'status':'WORKER_FAILED'}
        for row in rows:
            if row['id']==identifier:row['runtime_status']=state['status']
        (output/'coverage.json').write_text(json.dumps(report,indent=2)+'\n')
        print(identifier,state['status'],flush=True)


if __name__=='__main__':main()
