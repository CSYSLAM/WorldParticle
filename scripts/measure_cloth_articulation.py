"""Measure intrinsic robot joint/closing errors from completed recordings."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ['WP_VBD_NEWTON_ROOT']=str(ROOT/'.local/newton_pinned_25298')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--recordings',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd import math3d as so3
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options
    from wp_vbd.general_joint_export import export_spec
    from wp_vbd.general_joint_rows import coordinates
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init()
    def forbid(*args,**kwargs):raise AssertionError('Saved-state measurement executes no dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=forbid;cls.step=forbid
    run=json.loads((a.reference/'run.json').read_text())
    e=build(wp,newton,device='cpu',initialize_controls=False,**recorded_build_options(run))
    with np.load(a.reference/'trajectory.npz') as z:
        e.model.joint_q.assign(z['motor_target'][0])
        e.model.body_q.assign(z['body_pose'][0])
    spec=export_spec(e.model,run['solver_configuration'],newton,'cpu',allow_mimic=True)
    com=torch.cat((wp.to_torch(e.model.body_com).double(),torch.zeros(1,3,dtype=torch.float64)))
    driven_prismatic=(spec.drive_k[:,:3]>0).any(-1)
    finger=torch.where(driven_prismatic)[0]
    if len(finger)!=2:raise ValueError('This diagnostic expects the two driven gripper prismatic joints')

    def measure(folder):
        with np.load(folder/'trajectory.npz') as z:
            pose=torch.as_tensor(z['body_pose'].astype(np.float64))
            time=z['physical_time'].copy()
            targets=z['motor_target'].copy()
        q=so3.normalize(pose[...,3:])
        x=pose[...,:3]+so3.rotate(q,com[:-1])
        x=torch.cat((x,torch.zeros(len(x),1,3,dtype=x.dtype)),1)
        q=torch.cat((q,q.new_tensor([0.,0.,0.,1.]).expand(len(q),1,4)),1)
        with torch.no_grad():
            result=coordinates(spec,x[:,spec.owners],q[:,spec.owners],com[spec.owners],jacobian=False)
        columns=spec.target_index[finger,0].numpy()
        actual=result.axis[:,finger,0].numpy()
        structural=result.structural[:,finger]
        rows=[]
        for seconds in (0.,.1,.2,.4,.8,1.2,1.5,2.,2.5,3.,4.):
            if seconds>time[-1]+1e-8:continue
            i=int(np.argmin(abs(time-seconds)))
            rows.append(dict(time=float(time[i]),prismatic_m=actual[i].tolist(),
                target_m=targets[i,columns].tolist(),
                finger_structural_translation_m=structural[i,:,:3].norm(dim=-1).tolist(),
                finger_structural_rotation_rad=structural[i,:,3:].norm(dim=-1).tolist()))
        return dict(recording=str(folder),physical_seconds=float(time[-1]),samples=rows,
            maximum_prismatic_target_error_m=float(abs(actual-targets[:,columns]).max()),
            maximum_finger_structural_translation_m=float(structural[:,:,:3].norm(dim=-1).max()),
            maximum_finger_structural_rotation_rad=float(structural[:,:,3:].norm(dim=-1).max()))
    report=dict(reference=measure(a.reference),recordings=[measure(p) for p in a.recordings],
        native_solver_calls=0,encoder_calls=0,optimizer_updates=0,
        scope='Intrinsic prismatic closure and structural frame errors; descriptive, not a task success certificate')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
