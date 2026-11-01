"""Offline two-step teacher queries with explicit sampling boundaries.

No model is loaded. The three supported source contracts have no persistent
material/contact/joint history. Other demos must implement their histories
before reusing this collector. Full traces are initial-state proposals only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np


def worker(args,cfg):
    import newton
    import warp as wp
    from wp_vbd.official import make_example
    from wp_vbd.official_adapter import export_official,snapshot
    family=next(f for f in cfg['families'] if f['name']==args.family)
    episode=next(e for e in cfg['episodes'] if e['name']==args.episode)
    name=args.family+'_'+args.episode;directory=ROOT/cfg['report_dir'];directory.mkdir(parents=True,exist_ok=True)
    path=ROOT/cfg['data_dir']/(name+'.npz');report_path=directory/(name+'.json')
    if path.exists() or report_path.exists():raise FileExistsError('Keep query labels and admission evidence immutable')
    initial_path=ROOT/'.local/shared_multitype_reference_v20'/f"{name}_{family['initial_state_budget']}.npz"
    with np.load(initial_path) as archive:source={key:archive[key].copy() for key in archive.files}
    metadata=json.loads(str(source['metadata']));assert metadata['official_demo']==family['demo'] and metadata['parameter_factor']==episode['factor']
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    example,solvers,_=make_example(family['demo'],reference=True)
    assert len(solvers)==1;_,configuration=solvers[0];model=example.model
    if configuration['particle_enable_self_contact'] or configuration['rigid_contact_history'] or configuration['integrate_with_external_rigid_solver']:
        raise ValueError('An unimplemented persistent-history or external-coupling query cannot be approximated as stateless')
    if model.joint_count and np.any(model.joint_type.numpy()!=int(newton.JointType.FREE)):raise ValueError('Only free bodies are covered by this query history contract')
    if model.spring_count or model.attachment_particle_body_count:raise ValueError('Additional relations require their own query contract')
    for key in ('tet_materials','tri_materials','edge_bending_properties'):
        array=getattr(model,key,None)
        if array is not None and array.size:
            values=array.numpy();values[:,:min(3,values.shape[1])]*=episode['factor'];array.assign(values)
    static,current_metadata=export_official(example,configuration,family['demo'],newton)
    assert all(np.array_equal(value,source[key]) for key,value in static.items()),'Query asset/parameters changed'
    dt=metadata['dt'];length=float(static['reference_length']);horizon=cfg['horizon']
    anchors=np.linspace(0,len(source['x'])-1-horizon,cfg['windows_per_episode'],dtype=int)
    sequence=[];records=[];begin=time.perf_counter();roundtrip_max=0.
    def assign(state,input_state):
        n=model.particle_count;b=model.body_count
        if n:state.particle_q.assign(input_state['x'][:n]);state.particle_qd.assign(input_state['v'][:n])
        if b:
            q=input_state['q'][n:n+b];com=static['body_com'][n:n+b]
            rotated=com+2*np.cross(q[...,:3],np.cross(q[...,:3],com)+q[...,3:]*com)
            position=input_state['x'][n:n+b]-rotated
            state.body_q.assign(np.concatenate((position,q),-1));state.body_qd.assign(np.concatenate((input_state['v'][n:n+b],input_state['omega'][n:n+b]),-1))
        state.clear_forces()
    def query(input_state,budget):
        # Each trial starts with a fresh numerical solver. These contracts have
        # no physical/persistent history; setup buffers reset through step.
        options={key:value for key,value in configuration.items() if key not in ('iterations','deterministic')}
        solver=newton.solvers.SolverVBD(model=model,iterations=budget,deterministic=wp.DeterministicMode.RUN_TO_RUN,**options)
        assign(example.state_0,input_state);assign(example.state_1,input_state)
        states=[snapshot(static,model,example.state_0)]
        for _ in range(horizon):
            example.state_0.clear_forces()
            example.collision_pipeline.collide(example.state_0,example.contacts)
            solver.step(example.state_0,example.state_1,example.control,example.contacts,dt)
            example.state_0,example.state_1=example.state_1,example.state_0
            states.append(snapshot(static,model,example.state_0))
        return {key:np.stack([state[key] for state in states]) for key in states[0]}
    for index,anchor in enumerate(anchors):
        input_state={key:source[key][anchor].copy() for key in ('x','q','v','omega')}
        low,high=[query(input_state,budget) for budget in family['query_budgets']]
        assert all(np.array_equal(low[key][0],high[key][0]) for key in low)
        roundtrip=float(np.linalg.norm(high['x'][0]-input_state['x'],axis=-1).max()/length);roundtrip_max=max(roundtrip_max,roundtrip)
        mobile=static['movable'];position=np.linalg.norm(low['x'][1:,mobile].astype(np.float64)-high['x'][1:,mobile],axis=-1)
        a,b=[values['q'][1:,mobile].astype(np.float64) for values in (low,high)]
        cosine=np.abs((a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)))
        angular=float((2*np.arccos(cosine.clip(0,1))).max())
        velocity=float(np.linalg.norm(low['v'][1:,mobile].astype(np.float64)-high['v'][1:,mobile],axis=-1).max()*dt/length)
        omega=float(np.linalg.norm(low['omega'][1:,mobile].astype(np.float64)-high['omega'][1:,mobile],axis=-1).max()*dt)
        finite=all(np.isfinite(value).all() for value in high.values())
        valid=finite and position.max()/length<cfg['position_limit_over_L'] and angular<cfg['orientation_limit_rad'] and max(velocity,omega)<cfg['scaled_velocity_limit'] and roundtrip<cfg['initial_roundtrip_limit_over_L']
        if len(static['site_owner']):valid=valid and bool((high['x'][:,static['site_owner'],2]-static['plane_height']>=0).all())
        record={'anchor':int(anchor),'position_difference_over_L':float(position.max()/length),'orientation_difference_rad':angular,'dt_velocity_difference_over_L':velocity,'dt_angular_velocity_difference':omega,'finite':finite,'within_limits':bool(valid)}
        records.append(record);sequence.append(high);print(name,index+1,len(anchors),record,flush=True)
    states={key:np.concatenate([window[key] for window in sequence]) for key in sequence[0]}
    starts=np.arange(len(anchors),dtype=np.int64)*(horizon+1)
    qualified=all(record['within_limits'] for record in records)
    current_metadata.update(metadata)
    current_metadata.update(data_layout='teacher_queried_windows_v1',teacher_target='Fresh same-input low/high-budget two-step queries; original full trace supplies initial states only',teacher_iterations=family['query_budgets'][-1],teacher_substeps=len(anchors)*horizon,teacher_frames=None,parameter_factor=episode['factor'],query_history_policy='Fresh numerical state per window; no persistent physical/contact/joint history in these admitted contracts',validation_windows={'starts':starts.tolist(),'steps':horizon},qualified_window_horizon=horizon,qualified_windows=qualified)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**static,**states,qualified_starts=starts,qualified_step_indices=np.concatenate([starts+offset for offset in range(horizon)]),metadata=np.asarray(json.dumps(current_metadata)))
    report={'status':'PASS' if qualified else 'FAIL','name':name,'demo':family['demo'],'split':episode['split'],'factor':episode['factor'],'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'initial_states_source':str(initial_path.relative_to(ROOT)),'initial_states_sha256':hashlib.sha256(initial_path.read_bytes()).hexdigest(),'query_budgets':family['query_budgets'],'windows':records,'all_windows_qualified':qualified,'training_examples':len(starts),'maximum_initial_roundtrip_over_L':roundtrip_max,'seconds':time.perf_counter()-begin,'source_sha':cfg['newton_sha'],'config_sha256':hashlib.sha256(args.config.read_bytes()).hexdigest(),'training_admission_granted':False,'scope':cfg['scope']}
    report_path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({key:value for key,value in report.items() if key!='windows'},indent=2))
    return 0 if qualified else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'configs/qualified_windows_v20.json');parser.add_argument('--family');parser.add_argument('--episode');args=parser.parse_args()
    cfg=json.loads(args.config.read_text());assert subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip()==cfg['newton_sha']
    if args.family:
        if not args.episode:parser.error('A worker requires --episode')
        return worker(args,cfg)
    directory=ROOT/cfg['report_dir'];directory.mkdir(parents=True,exist_ok=True);(directory/'.gitignore').write_text('*.log\n*.npz\n')
    for family in cfg['families']:
        for episode in cfg['episodes']:
            name=family['name']+'_'+episode['name'];record=directory/(name+'.json')
            if record.exists():
                if json.loads(record.read_text())['status']!='PASS':raise RuntimeError('Keep failed query protocol and diagnose: '+name)
                continue
            with (directory/(name+'.log')).open('w') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--config',str(args.config),'--family',family['name'],'--episode',episode['name']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':raise SystemExit(main())
