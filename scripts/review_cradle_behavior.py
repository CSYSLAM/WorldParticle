"""Compare pendulum motion/transfer rather than only the workspace assertion."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,default=ROOT/'reports/mimic_v27/cradle_transfer_120.json');p.add_argument('--output',type=Path,default=ROOT/'reports/joint_contact_v28/transfer_behavior');args=p.parse_args()
    report=json.loads(args.native.read_text());assert report['original_test_final']=='PASS' and report['physical_substeps']==1200
    reference_path=ROOT/'.local/general_joint_v28/newton_cradle_authored.npz'
    with np.load(reference_path,allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata']));reference=np.concatenate((archive['x'],archive['q']),-1);mass=archive['mass'];inertia=archive['inertia'][:,1,1]
    with np.load(args.native.with_suffix('.npz'),allow_pickle=False) as archive:model=archive['body_pose'];time=archive['physical_substep']*metadata['dt']
    assert model.shape==reference.shape==(1201,5,7)
    def measured(pose):
        q=pose[...,3:];assert np.max(np.abs(q[...,[0,2]]))<1e-5
        theta=np.unwrap(2*np.arctan2(q[...,1],q[...,3]),axis=0)
        v=np.diff(pose[...,:3],axis=0,prepend=pose[:1,:,:3])/metadata['dt'];omega=np.diff(theta,axis=0,prepend=theta[:1])/metadata['dt']
        proxy=(.5*mass*np.sum(v*v,axis=-1)+.5*inertia*omega**2+mass*9.81*(pose[...,2]+1)).sum(-1)
        return theta,proxy
    a,e=measured(model);ar,er=measured(reference)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
    colors=['#2563eb','#d97706','#16a34a','#9333ea','#dc2626']
    for i,color in enumerate(colors):
        axes[0].plot(time,ar[:,i]*180/np.pi,color=color,label=f'ball {i+1}')
        axes[1].plot(time,a[:,i]*180/np.pi,color=color,label=f'ball {i+1}')
    axes[0].set(ylabel='Angle (deg)',title='VBD authored budget (10)');axes[0].legend(ncol=5,fontsize=8)
    axes[1].set(ylabel='Angle (deg)',title='Shared model, native pendulum/contact transfer')
    axes[2].plot(time,er,color='#111827',label='VBD');axes[2].plot(time,e,color='#2563eb',ls='--',label='Shared inference')
    axes[2].set(xlabel='Physical time (s)',ylabel='Kinetic + gravity (J)',title='Motion diagnostic, excludes contact/joint potential');axes[2].legend()
    for ax in axes:ax.grid(alpha=.2)
    args.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.output.with_suffix('.png'),dpi=160);plt.close(fig)
    result={'status':'PENDULUM_TRANSFER_MEASURED','checkpoint_sha256':report['checkpoint_sha256'],'physical_seconds':2.,'original_workspace_test':'PASS','per_ball_angle_rms_difference_rad':np.sqrt(np.mean((a-ar)**2,axis=0)).tolist(),'model_per_ball_peak_angle_rad':np.max(np.abs(a),axis=0).tolist(),'reference_per_ball_peak_angle_rad':np.max(np.abs(ar),axis=0).tolist(),'model_final_kinetic_gravity_over_initial':float(e[-1]/e[0]),'reference_final_kinetic_gravity_over_initial':float(er[-1]/er[0]),'reference_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),'full_vbd_prediction_calls':report['full_vbd_prediction_calls'],'teacher_reads_during_prediction':report['teacher_trajectory_reads'],'scope':'Offline same-time development behavior diagnostic. Workspace PASS alone is not a proof of correct transfer. Angle differences are diagnostic, not a demand for identical VBD trajectories; energy proxy excludes constraint/contact energy and uses native finite differences. No additional training count.'}
    args.output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
