"""Compare the pure rod predictor with the pinned standalone integrator."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']

import numpy as np
import torch
import warp as wp
from newton._src.solvers.vbd import rigid_vbd_kernels as reference
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.mixed_experiment import load_sample
from wp_vbd.mixed_physics import predictor
from wp_vbd.reference_tape import read_tape
from wp_vbd.rod_rows import rotate_pinned


def main():
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();torch.set_num_threads(2)
    demo='vbd.example_cable_bend_stiffness';directory=ROOT/'.local/official_substeps_v1'/demo
    with np.load(directory/'static.npz',allow_pickle=False) as data:
        static={key.removeprefix('solver0__model__'):data[key].copy() for key in data.files if key.startswith('solver0__model__')}
    records=read_tape(directory)
    for index,(fields,metadata) in enumerate(records):
        if index==1199:break
    n=len(static['body_q']);dt=metadata['dt']
    def array(value,dtype):return wp.array(np.asarray(value),dtype=dtype,device='cpu')
    poses=array(fields['input__body_q'],wp.transform);velocity=array(fields['input__body_qd'],wp.spatial_vector)
    previous=wp.zeros(n,dtype=wp.transform,device='cpu');target=wp.zeros_like(previous)
    wp.launch(reference.forward_step_rigid_bodies,n,inputs=[dt,array(static['gravity'],wp.vec3),array(static['body_world'],int),wp.ones(1,dtype=wp.bool,device='cpu'),array(fields['input__body_f'],wp.spatial_vector),array(static['body_com'],wp.vec3),array(static['body_inertia'],wp.mat33),array(static['body_inv_mass'],float),array(static['body_inv_inertia'],wp.mat33),poses,velocity],outputs=[previous,target],device='cpu')
    scene,_=load_sample(ROOT/'.local/rod_history_v9'/f'{demo}_train.npz',device='cpu');scene.use_exact_inertia=True
    pose=torch.from_numpy(fields['input__body_q'])[None];vel=torch.from_numpy(fields['input__body_qd'])[None];wrench=torch.from_numpy(fields['input__body_f'])[None]
    current=State(pose[...,:3]+rotate_pinned(pose[...,3:],scene.body_com),pose[...,3:],vel[...,:3],vel[...,3:])
    x,q=predictor(scene,current,dt,wrench[...,:3],wrench[...,3:]);origin=x-rotate_pinned(q,scene.body_com)
    expected=target.numpy();actual=torch.cat((origin,q),-1)[0].numpy()
    position_error=float(np.max(np.abs(expected[:,:3]-actual[:,:3])));rotation_error=float(np.max(np.abs(expected[:,3:]-actual[:,3:])))
    report={'status':'PASS' if position_error<5e-7 and rotation_error<5e-6 else 'FAIL','device':'cpu','physical_call':1199,'position_max_error_m':position_error,'quaternion_max_error':rotation_error,'full_vbd_step_calls':0,'scope':'Single independent forward integration, not constrained dynamics or task acceptance'}
    (ROOT/'reports/rod_history_v9/predictor_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    assert report['status']=='PASS',report


if __name__=='__main__':main()
