"""Offline conservative rod force balance on native or reference final poses."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-reports',type=Path,nargs='+',required=True)
    p.add_argument('--reference-probe',type=Path);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.rod_contact_data import load_reference
    from wp_vbd.rod_contact_system import strain,material_rows
    from wp_vbd.rod_rows import RodContext,automatic_rho
    from wp_vbd.data import State
    from wp_vbd import math3d as so3
    from types import SimpleNamespace
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,_=load_reference(ROOT/'.local/rod_branch_v43/y_junction_authored.npz',wp,newton,'cpu')
    poses=[]
    for report in a.native_reports:
        with np.load(report.with_suffix('.npz'),allow_pickle=False) as data:
            pose=data['final_accepted_body_pose_float64'] if 'final_accepted_body_pose_float64' in data else data['body_pose'][-1]
            velocity=data['final_accepted_body_velocity_float64'] if 'final_accepted_body_velocity_float64' in data else data['body_velocity'][-1]
            poses.append((str(report),pose,float(np.linalg.norm(velocity,axis=-1).max()),'accepted_float64' if 'final_accepted_body_pose_float64' in data else 'native_float32'))
    if a.reference_probe:
        with np.load(a.reference_probe.with_suffix('.npz'),allow_pickle=False) as data:
            poses.extend((name,data[name],None,'reference_float32') for name in data.files if name.endswith('_final_pose'))
    results=[];spec=scene.rod;dt=scene.metadata['dt']
    with torch.no_grad():
        for name,pose,speed,precision in poses:
            origin=torch.as_tensor(pose[:,:3],dtype=torch.float64);q=so3.normalize(torch.as_tensor(pose[:,3:],dtype=torch.float64))
            x=origin+so3.rotate(q,scene.body_com[:-1]);zero=x.new_zeros(1,1,3)
            state=State(torch.cat((x[None],zero),1),torch.cat((q[None],q.new_tensor([[[0.,0.,0.,1.]]])),1),torch.zeros_like(torch.cat((x[None],zero),1)),torch.zeros_like(torch.cat((x[None],zero),1)))
            c=strain(scene,state);rho=automatic_rho(spec.joint_stiffness,spec.rod_inverse_mass[spec.joints],spec.rod_inverse_inertia[spec.joints],dt)
            zeros=torch.zeros_like(c[...,3:])
            context=RodContext(spec.joint_stiffness,rho,spec.joint_stiffness*c,c,c,torch.zeros_like(spec.rod_damping),zeros,zeros,dt,0.,True)
            rows=material_rows(scene,state,SimpleNamespace(rod=context));res=c.new_zeros(1,scene.n,6)
            res=res.index_add(1,spec.joints.flatten(),rows['residual'].flatten(1,2));res[...,:3]-=scene.mass[None,:,None]*scene.gravity
            mobile=scene.movable;weight=scene.mass[mobile]*scene.gravity.norm()
            linear=res[0,mobile,:3].norm(dim=-1)/weight
            angular=res[0,mobile,3:].norm(dim=-1)/(weight*scene.length)
            results.append({'poses':name,'pose_precision':precision,'rms_linear_residual_over_body_weight':float(linear.square().mean().sqrt()),
                            'maximum_linear_residual_over_body_weight':float(linear.max()),
                            'rms_torque_residual_over_body_weight_times_reference_length':float(angular.square().mean().sqrt()),
                            'maximum_recorded_native_velocity_norm':speed})
    r={'status':'CONSERVATIVE_STATIC_BALANCE_DIAGNOSTIC','results':results,'new_optimizer_updates':0,'new_training_admissions':0,'learned_prediction_calls':0,
       'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'scope':'Gravity and exact conservative rod-energy gradient only, with physical K*c stress. No contact, damping, inertia or numerical warm-start force is included. This is a diagnostic for the suspended zero-Dahl Y, not a complete dynamic residual or acceptance gate.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))


if __name__=='__main__':main()
