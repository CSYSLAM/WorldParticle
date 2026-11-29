"""Measure instantaneous active-interface slip separately from bulk sag."""
import argparse
import functools
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recording',type=Path,required=True)
p.add_argument('--capture-time',type=float,default=1.4);p.add_argument('--end-time',type=float,default=2.9)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
from wp_vbd.newton_source import activate_newton_source
activate_newton_source()
import numpy as np
import torch
import warp as wp
import newton
from wp_vbd.piper_soft_place_scene import build
from wp_vbd.surface_joint_scene import export_model
from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
from wp_vbd import math3d as so3
from wp_vbd.data import State
torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
def forbid(*args,**kwargs):raise AssertionError('Saved-interface measurement runs no dynamics')
for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
    cls.__init__=functools.wraps(cls.__init__)(forbid);cls.step=forbid
run=json.loads((a.recording/'run.json').read_text());params=run['physical_parameters']
a.output.parent.mkdir(parents=True,exist_ok=True)
e=build(wp,newton,asset=run['asset'],output=a.output.parent/'active_slip_piper_asset',device='cpu',initialize_controls=False,friction=params['friction'])
scene=export_model(e.model,run['solver_configuration'],run['scene'],newton,run['physical_dt'],'cpu')
scene.metadata['detection_motion_budget']=.012
oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton)
fingers=[i for i,label in enumerate(e.model.body_label) if label.rsplit('/',1)[-1] in ('link7','link8')]
with np.load(a.recording/'trajectory.npz') as z:arrays={k:z[k].copy() for k in ['particle_position','particle_velocity','body_pose','body_velocity','physical_time']}
n,b=e.model.particle_count,e.model.body_count;times=arrays['physical_time'];count=len(times)
x=scene.rest_x[None].expand(count,-1,-1).clone();q=scene.rest_q[None].expand(count,-1,-1).clone();v=torch.zeros_like(x);omega=torch.zeros_like(x)
pose=torch.as_tensor(arrays['body_pose'],dtype=x.dtype);q[:,n:n+b]=so3.normalize(pose[...,3:])
x[:,:n]=torch.as_tensor(arrays['particle_position']);x[:,n:n+b]=pose[...,:3]+so3.rotate(q[:,n:n+b],scene.body_com[n:n+b])
v[:,:n]=torch.as_tensor(arrays['particle_velocity']);bv=torch.as_tensor(arrays['body_velocity'])
v[:,n:n+b]=bv[...,:3];omega[:,n:n+b]=bv[...,3:]
first=int(np.argmin(abs(times-a.capture_time)));last=int(np.argmin(abs(times-a.end_time)))
rows=[]
for index in range(first+1,last+1):
    state=State(x[index:index+1],q[index:index+1],v[index:index+1],omega[index:index+1])
    old=State(x[index-1:index],q[index-1:index],v[index-1:index],omega[index-1:index])
    soft=oracle.query(state).soft
    point,jac,depth=soft.geometry(state,scene.body_com)
    eligible=soft.mesh_force_filter(state,scene.body_com)[0] if soft.mesh_force_filter is not None else torch.ones_like(depth[0],dtype=torch.bool)
    selected=eligible&(depth[0]>1e-6)&torch.isin(soft.ports.ids[:,0]-n,torch.tensor(fingers))
    if not selected.any():
        rows.append(dict(time=float(times[index]),contacts=0,discrete_down_mm=0.,endpoint_down_mm=0.));continue
    previous=soft.geometry(old,scene.body_com,jacobian=False)[0]
    movement=point[:,:,1]-point[:,:,0]-previous[:,:,1]+previous[:,:,0]
    normal=soft.normal.to(movement);movement=movement-(movement*normal).sum(-1,keepdim=True)*normal
    velocity=torch.einsum('brsci,brsi->brc',soft.ports.relative_jacobian(jac),torch.cat((state.v,state.omega),-1)[:,soft.ports.ids])
    velocity=velocity-(velocity*normal).sum(-1,keepdim=True)*normal
    weight=depth[0,selected].clamp_min(0);weight/=weight.sum()
    dt=float(times[index]-times[index-1])
    rows.append(dict(time=float(times[index]),contacts=int(selected.sum()),
        discrete_down_mm=float(-(movement[0,selected,2]*weight).sum()*1000),
        endpoint_down_mm=float(-(velocity[0,selected,2]*weight).sum()*dt*1000)))
result=dict(recording=str(a.recording),interval=[float(times[first]),float(times[last])],
    integrated_active_interface_down_mm=sum(r['discrete_down_mm'] for r in rows),
    integrated_active_endpoint_slip_down_mm=sum(r['endpoint_down_mm'] for r in rows),
    minimum_active_rows=min(r['contacts'] for r in rows),samples=rows,
    scope='Current eligible actual finger contacts only; each interval tracks its current barycentric material point with fixed current body-local anchor. Separate from following initial patch points after they leave contact; saved-frame discrete metric, not continuous no-slip certification.',
    native_dynamics_calls=0,optimizer_updates=0)
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
