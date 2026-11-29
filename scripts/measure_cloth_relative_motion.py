"""Audit saved cloth/gripper motion without dynamics or GPU work."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ['CUDA_VISIBLE_DEVICES']=''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--motion-target-radius',type=int,default=0)
    args=parser.parse_args()
    import numpy as np
    from wp_vbd.newton_source import activate_newton_source,source_record
    activate_newton_source()
    import warp as wp
    import newton
    from wp_vbd.franka_cloth_corner_scene import build,recorded_build_options,TOOL_OFFSET
    wp.init();wp.set_device('cpu')
    def forbidden(*args,**kwargs):raise AssertionError('Saved-state audit must not run dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbidden;cls.step=forbidden
    def rotate(q,value):
        xyz=q[...,:3];value=np.broadcast_to(value,xyz.shape)
        return value+2*np.cross(xyz,np.cross(xyz,value)+q[...,3:]*value)
    quantiles=[0.,.5,.95,1.]
    results=[]
    for folder in args.recordings:
        run=json.loads((folder/'run.json').read_text())
        if run['status']!='COMPLETE':raise ValueError('Complete saved trajectories required')
        if run['newton_source']['revision']!=source_record()['revision']:raise ValueError('Recorded Newton revision mismatch')
        e=build(wp,newton,device='cpu',initialize_controls=False,**recorded_build_options(run))
        wrist=next(i for i,label in enumerate(e.model.body_label) if label.rsplit('/',1)[-1]=='fr3_link7')
        with np.load(folder/'trajectory.npz') as tape:
            corner=int(tape['corner_id']) if 'corner_id' in tape else e.corner_id
            pose=tape['body_pose'][:,wrist].astype(np.float64)
            velocity=tape['body_velocity'][:,wrist].astype(np.float64)
            x=tape['particle_position'][:,corner].astype(np.float64)
            v=tape['particle_velocity'][:,corner].astype(np.float64)
            times=tape['physical_time'].astype(np.float64)
            fit_arrays={key:tape[key] for key in ('physical_time','particle_position','body_pose')} if args.motion_target_radius else None
        q=pose[:,3:];q=q/np.linalg.norm(q,axis=-1,keepdims=True)
        tool=pose[:,:3]+rotate(q,np.asarray(TOOL_OFFSET))
        # Pinned Newton state.py: linear COM velocity FIRST, angular LAST.
        omega=velocity[:,3:]
        tool_v=velocity[:,:3]+np.cross(omega,rotate(q,np.asarray(TOOL_OFFSET)-e.model.body_com.numpy()[wrist]))
        relative_world=v-tool_v-np.cross(omega,x-tool)
        inverse=q*np.array([-1.,-1.,-1.,1.])
        local=rotate(inverse,x-tool)
        relative=rotate(inverse,relative_world)
        observed=np.gradient(local,times,axis=0,edge_order=2)
        keep=times>2.2 if times[-1]>3. else times>.2
        def quantile(value):return np.quantile(value[keep],quantiles).tolist()
        result=dict(source=str(folder),mode=run['mode'],
            time_interval=[float(times[keep][0]),float(times[keep][-1])],
            saved_interval_median_s=float(np.median(np.diff(times))),
            distance_quantiles_m=quantile(np.linalg.norm(local,axis=-1)),
            relative_velocity_quantiles_m_s=quantile(np.linalg.norm(relative,axis=-1)),
            pose_secant_relative_speed_quantiles_m_s=quantile(np.linalg.norm(observed,axis=-1)),
            velocity_pose_derivative_difference_quantiles_m_s=quantile(np.linalg.norm(relative-observed,axis=-1)))
        if fit_arrays is not None:
            from wp_vbd.native_motion_targets import motion_targets
            fit=motion_targets(fit_arrays,e.model.body_com.numpy(),args.motion_target_radius)
            fitted_body=fit['body_velocity'][:,wrist];fitted_omega=fitted_body[:,3:]
            fitted_tool_v=fitted_body[:,:3]+np.cross(fitted_omega,rotate(q,np.asarray(TOOL_OFFSET)-e.model.body_com.numpy()[wrist]))
            fitted=fit['particle_velocity'][:,corner]-fitted_tool_v-np.cross(fitted_omega,x-tool)
            result['observed_target_relative_speed_quantiles_m_s']=quantile(np.linalg.norm(fitted,axis=-1))
        results.append(result)
    report=dict(scope='Saved observations only; no dynamics or geometric correction. Centered derivatives diagnose interval consistency, not exact instantaneous velocity.',
        body_velocity_convention='Pinned Newton: first 3 linear COM, last 3 angular, both world frame',
        motion_target_radius=args.motion_target_radius,
        newton_source=source_record(),quantiles=quantiles,cases=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
