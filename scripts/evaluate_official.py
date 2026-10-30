"""Teacher-free autoregressive rollout, with per-scene physical timestep."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from wp_vbd import math3d as so3
from wp_vbd.mixed_experiment import configure,load_sample,select,controlled_start
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.runtime import CapturedStepper


def evaluate(model,path,*,steps=None,save=None):
    scene,states=load_sample(path);count=len(states['x'])-1 if steps is None else min(steps,len(states['x'])-1)
    current=select(states,slice(0,1));dt=scene.metadata['dt']
    graph=CapturedStepper(model,scene,current,dt)
    predicted=[current];times=[];failure=None;root_entities=0;stationary_steps=0
    for step in range(count):
        current=controlled_start(scene,current,states,step)
        torch.cuda.synchronize();begin=time.perf_counter();candidate,d=graph.step(current);torch.cuda.synchronize();times.append(time.perf_counter()-begin)
        if not bool(d['accepted'].all()):
            failure={'step':step,'rejected_entities':int(d['rejected_entities'].sum()),'max_preconditioned_residual':float(d['rejected_physical_step'].abs().max()),'minimum_cost_change':float(d['rejected_model_cost_change'].min())};break
        root_entities+=int(d['numerical_root_entities'].sum())
        stationary_steps+=int(torch.equal(candidate.x[:,scene.movable],current.x[:,scene.movable]) and torch.equal(candidate.q[:,scene.movable],current.q[:,scene.movable]))
        current=candidate;predicted.append(current)
    trajectory={key:torch.cat([getattr(s,key) for s in predicted],0) for key in ('x','q','v','omega')}
    objects=[]
    for obj,group in enumerate(scene.metadata['groups']):
        mask=(scene.object_id==obj)&scene.movable
        if not bool(mask.any()):continue
        error=(trajectory['x'][:,mask]-states['x'][:len(predicted),mask]).norm(dim=-1)/scene.length
        angle=so3.log(so3.multiply(trajectory['q'][:,mask],so3.conjugate(states['q'][:len(predicted),mask]))).norm(dim=-1)
        initial=scene.rest_x[scene.object_id==obj];extent=float((initial.amax(0)-initial.amin(0)).amax())
        natural=max(extent,scene.length if group['family'] in ('rigid','joint','rod') else 1e-6)
        rmse=float(error.square().mean().sqrt());p95=float(torch.quantile(error.flatten(),.95))
        objects.append({'name':group['name'],'family':group['family'],'rmse_over_L':rmse,'p95_over_L':p95,'scene_length_m':scene.length,'object_length_m':natural,'object_length_basis':'declared_reference_for_body_groups' if group['family'] in ('rigid','joint','rod') else 'rest_mesh_extent','rmse_m':rmse*scene.length,'rmse_over_object_length':rmse*scene.length/natural,'p95_over_object_length':p95*scene.length/natural,'angular_rmse':float(angle.square().mean().sqrt()) if group['family'] in ('rigid','joint','rod') else None})
    # Check restart/teacher independence with poisoned future labels. The
    # captured callable receives only state and parameters in either run.
    first=graph.step(controlled_start(scene,select(states,slice(0,1)),states,0))[0]
    fixed=float((trajectory['x'][:,~scene.movable]-states['x'][:len(predicted),~scene.movable]).abs().max()) if bool((~scene.movable).any()) else 0.
    for value in states.values():value[1:]=float('nan')
    replay=graph.step(controlled_start(scene,select(states,slice(0,1)),states,0))[0]
    poison_error=max(float((getattr(first,k)-getattr(replay,k)).abs().max()) for k in ('x','q','v','omega'))
    assert poison_error==0
    if save:
        save.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(save,**{k:v.cpu().numpy() for k,v in trajectory.items()})
    minimum_det=None
    if len(scene.tets):
        p=trajectory['x'][:,scene.tets];f=(p[:,:,1:]-p[:,:,:1]).transpose(-1,-2)@scene.tet_Dm;minimum_det=float(torch.linalg.det(f).min())
    report={'dataset':str(path),'demo':scene.metadata.get('official_demo','mixed_replay'),'accepted':failure is None,'completed_substeps':len(predicted)-1,'requested_substeps':count,'physical_seconds':dt*(len(predicted)-1),'dt':dt,'objects':objects,'failure':failure,'fixed_position_max_error':fixed,'minimum_detF':minimum_det,'maximum_linear_velocity':float(trajectory['v'].norm(dim=-1).max()),'step_median_ms':1000*float(np.median(times)),'future_teacher_poison_error':poison_error,'numerical_root_entity_count':root_entities,'entire_scene_stationary_steps':stationary_steps}
    del graph;return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/shared_official_v5.json');p.add_argument('--checkpoint',type=Path);p.add_argument('--data',type=Path,nargs='+',required=True);p.add_argument('--steps',type=int);p.add_argument('--report',type=Path,required=True);p.add_argument('--save',action='store_true');a=p.parse_args()
    config=json.loads(a.config.read_text());configure(config);sys.modules['newton']=None
    checkpoint=a.checkpoint or ROOT/config['checkpoint_dir']/'shared.pt'
    checkpoint_bytes=checkpoint.read_bytes();stored=torch.load(io.BytesIO(checkpoint_bytes),weights_only=True);model=MixedSolver(config['model']).cuda().eval();model.load_state_dict(stored['model'])
    results=[]
    report={'status':'RUNNING','architecture':model.architecture_id,'checkpoint_sha256':hashlib.sha256(checkpoint_bytes).hexdigest(),'same_checkpoint_all_scenes':True,'newton_import_blocked':True,'results':results,'all_official_demo_acceptance':False}
    a.report.parent.mkdir(parents=True,exist_ok=True)
    def persist():
        temporary=a.report.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(a.report)
    persist()
    try:
        with torch.no_grad():
            for index,path in enumerate(a.data):
                save=a.report.parent/(f'{index:02d}_'+path.stem+'_prediction.npz') if a.save else None
                row=evaluate(model,path,steps=a.steps,save=save)
                if save:row.update(prediction_path=str(save),prediction_sha256=hashlib.sha256(save.read_bytes()).hexdigest())
                results.append(row);persist();print(json.dumps(row),flush=True)
    except Exception as error:
        report.update(status='RESOURCE_ERROR' if isinstance(error,torch.cuda.OutOfMemoryError) else 'ERROR',error=str(error));persist();raise
    report['status']='ROLLOUT_EXECUTED' if all(r['accepted'] for r in results) else 'FAIL';persist()

if __name__=='__main__':main()
