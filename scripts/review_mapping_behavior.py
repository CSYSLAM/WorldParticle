"""Compare the trained material-mapping task at the same physical times."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from wp_vbd import math3d as so3


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',default='shared_legacy_suite_v25');args=parser.parse_args()
    directory=ROOT/'reports'/args.stage;report=json.loads((directory/'native/mapping.json').read_text())
    model_path=directory/'native/mapping.npz';reference=ROOT/'.local/rod_boundary_v11/mapping_full_probe.npz'
    assert hashlib.sha256(model_path.read_bytes()).hexdigest()==report['trajectory_output']['sha256']
    with np.load(model_path,allow_pickle=False) as model,np.load(reference,allow_pickle=False) as teacher:
        metadata=json.loads(str(teacher['metadata']));assert metadata['official_demo']==report['demo'] and metadata['body_position_representation']=='origin' and metadata['parameter_factor']==1.
        assert abs(metadata['dt']-report['dt'])<1e-15
        steps=model['physical_substep'];assert steps[0]==0 and steps[-1]==5100 and np.all(np.diff(steps)==10)
        pose=model['body_pose'].astype(np.float64);tx=teacher['x'][steps].astype(np.float64);tq=teacher['q'][steps].astype(np.float64)
        fixed=teacher['kinematic_ids']
        # This old reference's initial snapshot was taken after prescribing
        # command 0 (at h), while all states i>=1 are post-step outputs.
        # Native frame 0 is before any command. Reconstruct only that initial
        # boundary from the authored rest fields; never shift dynamic states.
        np.testing.assert_array_equal(tq[0,fixed],teacher['input_q'][0])
        initial_boundary_offset=float(np.abs(tq[0,fixed]-teacher['rest_q'][fixed]).max())
        tx[0,fixed]=teacher['rest_x'][fixed];tq[0,fixed]=teacher['rest_q'][fixed]
        np.testing.assert_allclose(pose[0,:,:3],tx[0],rtol=0,atol=1e-6);np.testing.assert_allclose(pose[0,:,3:],tq[0],rtol=0,atol=1e-6)
        rest=torch.tensor(tq[0]);axis=so3.rotate(rest,torch.tensor([0.,0.,1.],dtype=torch.float64))
        def twists(q):
            value=(so3.log(so3.multiply(torch.tensor(q),so3.conjugate(rest)))*axis).sum(-1).numpy()
            return np.where((value[:,-1]<value[:,0])[:,None],-value,value)
        model_twist=twists(pose[...,3:]);teacher_twist=twists(tq)
        # The official helper uses acos(raw w), without normalizing its
        # prescribed quaternion. Keep its task metric and normalized SO(3)
        # orientation diagnostics distinct instead of widening a tolerance.
        sys.path.insert(0,'/home/oem/code/engine/newton')
        from newton.examples.vbd.example_cable_torsion_material_mapping import Example
        official=[]
        for qnow,qrest in zip(pose[-1,:,3:],pose[0,:,3:],strict=True):
            axis_raw,angle_raw=Example._quat_axis_angle(Example._quat_mul(qnow,Example._quat_conj(qrest)))
            tangent_raw=Example._quat_rotate(qrest,np.array([0.,0.,1.]))
            official.append(float(np.dot(axis_raw,tangent_raw)*angle_raw))
        official=np.asarray(official)
        if official[-1]<official[0]:official=-official
        np.testing.assert_allclose(official,report['original_task_metrics']['twists_radians'],rtol=1e-10,atol=1e-10)
        distance=np.linalg.norm(pose[...,:3]-tx,axis=-1)
    ideal=np.linspace(0,np.pi/2,pose.shape[1]);profile=model_twist[-1]-ideal
    metrics={'status':'FULL_MAPPING_TASK_AND_BEHAVIOR_DIAGNOSTICS_PASS','checkpoint_sha256':report['checkpoint_sha256'],'physical_seconds':report['physical_seconds'],'same_initial_poses':True,'same_physical_time_sampling':True,'initial_boundary_reconstruction':{'raw_quaternion_component_offset':initial_boundary_offset,'reason':'Old reference first snapshot already contains prescribed command 0 at h. For time zero only, kinematic poses use authored rest fields; later output times and all dynamic states are unmodified.'},'original_final_check':report['test_final'],'model_final_profile_rms_degrees':float(np.rad2deg(np.sqrt(np.mean(profile**2)))),'model_final_tip_degrees':float(np.rad2deg(model_twist[-1,-1])),'teacher_final_tip_degrees':float(np.rad2deg(teacher_twist[-1,-1])),'model_teacher_twist_rms_degrees':float(np.rad2deg(np.sqrt(np.mean((model_twist-teacher_twist)**2)))),'model_teacher_body_origin_rms_m':float(np.sqrt(np.mean(distance**2))),'teacher_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),'teacher_iterations':metadata['teacher_iterations'],'full_vbd_prediction_calls':report['full_vbd_calls'],'teacher_trajectory_reads_during_prediction':report['trajectory_files_read'],'scope':'Default material development behavior at equal physical times. Reference is read only by this offline diagnostic; original strict check remains separate. No held-out material, speedup or all-51 claim.'}
    metrics['orientation_diagnostic']='Normalized SO(3) log projected on the rest material tangent; not the official unnormalized-quaternion acos helper.'
    metrics['official_final_profile_rms_degrees']=float(np.rad2deg(np.sqrt(np.mean((official-ideal)**2))))
    metrics['maximum_final_native_quaternion_norm_error']=float(np.abs(np.linalg.norm(pose[-1,:,3:],axis=-1)-1).max())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    time=steps*report['dt'];fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    axes[0].plot(np.rad2deg(teacher_twist[-1]),label='VBD finite-budget reference',color='#6b7280',lw=2.5)
    axes[0].plot(np.rad2deg(model_twist[-1]),label='Shared model',color='#2563eb',ls='--',lw=1.8)
    axes[0].set(xlabel='Cable segment',ylabel='Twist (degrees)',title='Final twist distribution at 8.5 s');axes[0].legend(fontsize=8)
    middle=pose.shape[1]//2
    axes[1].plot(time,np.rad2deg(teacher_twist[:,middle]),color='#6b7280',lw=2.5,label='VBD middle segment')
    axes[1].plot(time,np.rad2deg(model_twist[:,middle]),color='#2563eb',ls='--',label='Shared model middle segment')
    axes[1].set(xlabel='Physical time (s)',ylabel='Twist (degrees)',title='Twist transmission over time');axes[1].legend(fontsize=8)
    for axis_plot in axes:axis_plot.grid(alpha=.2)
    fig.savefig(directory/'mapping_behavior.png',dpi=170);plt.close(fig)
    assert report['test_final']=='PASS' and report['failure'] is None and report['frames']==510
    (directory/'mapping_behavior.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
