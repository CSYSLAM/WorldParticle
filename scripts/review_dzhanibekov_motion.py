"""Independent NumPy rigid-motion measurements from native inference output."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def rotation(q):
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    x,y,z,w=np.moveaxis(q,-1,0)
    return np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report',type=Path,required=True)
    parser.add_argument('--output-prefix',type=Path,required=True)
    parser.add_argument('--vbd-reference',type=Path,help='Optional standalone same-h original VBD report')
    args=parser.parse_args()
    for suffix in ('.json','.png'):
        if args.output_prefix.with_suffix(suffix).exists():raise FileExistsError(args.output_prefix.with_suffix(suffix))
    native=json.loads(args.native_report.read_text())
    assert native['demo']=='basic.example_basic_dzhanibekov'
    assert native['full_vbd_calls']==native['trajectory_files_read']==0 and native['learning_enabled']
    trace=Path(native['trajectory_output']['path']);digest=hashlib.sha256(trace.read_bytes()).hexdigest()
    assert digest==native['trajectory_output']['sha256']
    with np.load(trace,allow_pickle=False) as archive:
        data={name:archive[name].copy() for name in archive.files}
    metadata=json.loads(str(data['metadata']))
    assert metadata['checkpoint_sha256']==native['checkpoint_sha256'] and metadata['dt']==native['dt']
    pose=data['body_pose'].astype(np.float64);velocity=data['body_velocity'].astype(np.float64)
    assert pose.shape==(native['frames']+1,1,7) and velocity.shape==(*pose.shape[:2],6)
    assert np.array_equal(data['physical_substep'],np.arange(len(pose))*4)
    assert all(np.isfinite(data[name]).all() for name in ('body_pose','body_velocity','body_inertia','body_com','body_mass','gravity'))
    assert not np.any(data['gravity']) and data['body_mass'][0]>0
    inertia=data['body_inertia'][0].astype(np.float64)
    assert np.linalg.eigvalsh(inertia).min()>0
    rotations=rotation(pose[:,0,3:]);omega=velocity[:,0,3:]
    center=pose[:,0,:3]+np.einsum('tij,j->ti',rotations,data['body_com'][0])
    world_inertia=rotations@inertia@rotations.transpose(0,2,1)
    momentum=np.einsum('tij,tj->ti',world_inertia,omega)
    rotational_energy=.5*np.einsum('ti,ti->t',omega,momentum)
    assert rotational_energy[0]>0 and np.linalg.norm(momentum[0])>0
    energy_ratio=rotational_energy/rotational_energy[0]
    momentum_error=np.linalg.norm(momentum-momentum[0],axis=-1)/np.linalg.norm(momentum[0])
    center_drift=np.linalg.norm(center-center[0],axis=-1)
    stem_cosine=np.einsum('ti,i->t',rotations[:,:,1],rotations[0,:,1])
    time=data['physical_substep']*native['dt'];flipped=np.flatnonzero(stem_cosine<0)
    result={'status':'INDEPENDENT_NATIVE_FREE_BODY_MOTION_MEASURED',
            'demo':native['demo'],'native_runtime_status':native['status'],'native_terminal_check':native['test_final'],
            'native_report_sha256':hashlib.sha256(args.native_report.read_bytes()).hexdigest(),
            'checkpoint_sha256':native['checkpoint_sha256'],'trajectory_sha256':digest,
            'frames':native['frames'],'physical_seconds':float(time[-1]),
            'flip_observed':bool(len(flipped)),'first_negative_stem_cosine_seconds':float(time[flipped[0]]) if len(flipped) else None,
            'minimum_stem_cosine':float(stem_cosine.min()),'maximum_center_of_mass_drift_m':float(center_drift.max()),
            'initial_rotational_energy_j':float(rotational_energy[0]),'final_rotational_energy_ratio':float(energy_ratio[-1]),
            'minimum_rotational_energy_ratio':float(energy_ratio.min()),'maximum_rotational_energy_ratio':float(energy_ratio.max()),
            'maximum_relative_world_angular_momentum_error':float(momentum_error.max()),
            'maximum_native_quaternion_norm_error':float(np.abs(np.linalg.norm(pose[:,0,3:],axis=-1)-1).max()),
            'native_authored_fps':native['authored_frames_per_second'],'native_physical_to_wall_ratio':native['simulation_to_wall_ratio'],
            'full_vbd_prediction_calls':0,'teacher_trajectory_reads':0,
            'reviewer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Independent NumPy measurements using native poses, COM velocities and exported body-frame inertia. Original flip/finite/COM terminal check is separate. Energy/angular momentum are measured without invented pass thresholds or a VBD speedup claim; full51/material/geometry/realtime acceptance remains incomplete.'}
    reference_curves=None
    if args.vbd_reference:
        reference=json.loads(args.vbd_reference.read_text());reference_path=Path(reference['trajectory_output']['path'])
        assert reference['status']=='OFFLINE_VBD_REFERENCE_COMPLETE' and reference['test_final']=='PASS'
        assert reference['dt']==native['dt'] and reference['frames']==native['frames']
        assert reference['full_vbd_reference_calls']==native['physical_substeps']
        assert hashlib.sha256(reference_path.read_bytes()).hexdigest()==reference['trajectory_output']['sha256']
        with np.load(reference_path,allow_pickle=False) as archive:source={name:archive[name].copy() for name in archive.files}
        for name in ('body_mass','body_inertia','body_com','gravity'):
            assert np.array_equal(data[name],source[name]),'Reference asset changed: '+name
        assert np.array_equal(data['body_pose'][0],source['body_pose'][0])
        assert np.array_equal(data['body_velocity'][0],source['body_velocity'][0])
        ref_pose=source['body_pose'].astype(np.float64);ref_r=rotation(ref_pose[:,0,3:])
        ref_omega=source['body_velocity'][:,0,3:].astype(np.float64)
        ref_l=np.einsum('tij,tj->ti',ref_r@inertia@ref_r.transpose(0,2,1),ref_omega)
        ref_e=.5*np.einsum('ti,ti->t',ref_omega,ref_l);ref_er=ref_e/ref_e[0]
        ref_cos=np.einsum('ti,i->t',ref_r[:,:,1],ref_r[0,:,1])
        ref_negative=np.flatnonzero(ref_cos<0)
        ref_l_error=np.linalg.norm(ref_l-ref_l[0],axis=-1)/np.linalg.norm(ref_l[0])
        ref_center=ref_pose[:,0,:3]+np.einsum('tij,j->ti',ref_r,source['body_com'][0])
        reference_curves=(ref_cos,ref_er,ref_l_error,np.linalg.norm(ref_center-ref_center[0],axis=-1))
        result['same_asset_initial_state_and_static_fields_exact']=True
        result['offline_vbd_control']={'report_sha256':hashlib.sha256(args.vbd_reference.read_bytes()).hexdigest(),
                                       'trajectory_sha256':reference['trajectory_output']['sha256'],
                                       'full_vbd_reference_calls':reference['full_vbd_reference_calls'],
                                       'final_rotational_energy_ratio':float(ref_er[-1]),
                                       'maximum_relative_world_angular_momentum_error':float(ref_l_error.max()),
                                       'first_negative_stem_cosine_seconds':float(time[ref_negative[0]]) if len(ref_negative) else None}
        result['comparison_to_authored_vbd']={'stem_cosine_rmse':float(np.sqrt(np.mean((stem_cosine-ref_cos)**2))),
                                             'maximum_energy_ratio_absolute_difference':float(np.abs(energy_ratio-ref_er).max()),
                                             'final_energy_ratio_absolute_difference':float(abs(energy_ratio[-1]-ref_er[-1])),
                                             'scope':'Same authored h and4 original VBD iterations, independent offline control. No ideal-physics equivalence or converged teacher claim.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
    axes[0].plot(time,stem_cosine);axes[0].axhline(0,color='black',lw=.6);axes[0].set_ylabel('Stem cosine')
    axes[1].plot(time,energy_ratio,label='Rotational energy / initial');axes[1].plot(time,momentum_error,label='Relative angular momentum error');axes[1].legend()
    axes[2].plot(time,center_drift*1000);axes[2].set_ylabel('COM drift [mm]');axes[2].set_xlabel('Physical time [s]')
    if reference_curves is not None:
        ref_cos,ref_er,ref_le,ref_drift=reference_curves
        axes[0].plot(time,ref_cos,'--',label='Original VBD');axes[0].legend()
        axes[1].plot(time,ref_er,'--',label='Original VBD energy / initial')
        axes[1].plot(time,ref_le,'--',label='Original VBD angular momentum error');axes[1].legend()
        axes[2].plot(time,ref_drift*1000,'--')
    for axis in axes:axis.grid(alpha=.25)
    fig.suptitle('Selected shared648: native Dzhanibekov motion')
    fig.tight_layout();args.output_prefix.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix('.png'),dpi=140);plt.close(fig)
    args.output_prefix.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
