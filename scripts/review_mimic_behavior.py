"""Offline full-cycle motion comparison; no teacher input to inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',default='shared_mimic_v27');args=p.parse_args()
    directory=ROOT/'reports'/args.stage;native=json.loads((directory/'mimic_default_360.json').read_text())
    assert native['original_test_final']=='PASS' and native['physical_substeps']==360
    path=ROOT/'.local/mimic_v27/default_authored.npz'
    with np.load(path,allow_pickle=False) as archive:
        reference=archive['native_body_pose'];metadata=json.loads(str(archive['metadata']));target=np.r_[0.,archive['input_joint_target'][:,0,3]]
    with np.load(directory/'mimic_default_360.npz',allow_pickle=False) as archive:
        model=archive['body_pose'];time=archive['physical_substep']*metadata['dt']
    assert reference.shape==model.shape==(361,2,7) and len(time)==361
    ratio=native['mimic_task']['coupling_ratio']
    def curves(pose):
        q=pose[:,0,3:];angle=2*np.arctan2(q[:,2],q[:,3]);angle=np.arctan2(np.sin(angle),np.cos(angle))
        travel=pose[:,1,2]-reference[0,1,2]
        return angle,travel,travel-ratio*angle
    a,x,c=curves(model);ar,xr,cr=curves(reference)
    metrics={}
    for name,v,r in [('screw_angle',a,ar),('nut_travel',x,xr)]:
        rms=float(np.mean((v-r)**2)**.5);peak=float(abs(r).max())
        metrics[name]={'rms_difference':rms,'reference_peak':peak,'rms_over_reference_peak':rms/peak,'model_peak':float(abs(v).max()),'positive_and_negative_motion':bool(v.max()>.5*peak and v.min()<-.5*peak)}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for ax,y,yr,title,unit in [(axes[0,0],a,ar,'Screw angle','rad'),(axes[0,1],x,xr,'Nut travel','m')]:
        ax.plot(time,yr,color='#111827',label='VBD authored budget (2)');ax.plot(time,y,color='#2563eb',ls='--',label='Shared inference')
        ax.set(xlabel='Physical time (s)',ylabel=unit,title=title);ax.legend(fontsize=8);ax.grid(alpha=.2)
    axes[0,0].plot(time,target,color='#9ca3af',ls=':',label='Drive target');axes[0,0].legend(fontsize=8)
    axes[1,0].plot(ar,xr,color='#111827',label='VBD');axes[1,0].plot(a,x,color='#2563eb',ls='--',label='Shared inference')
    axes[1,0].set(xlabel='Screw angle (rad)',ylabel='Nut travel (m)',title='Pitch coupling');axes[1,0].grid(alpha=.2)
    axes[1,1].plot(time,cr*1e6,color='#111827',label='VBD');axes[1,1].plot(time,c*1e6,color='#2563eb',ls='--',label='Shared inference')
    axes[1,1].set(xlabel='Physical time (s)',ylabel='Coupling error (micrometre)',title='After native float32 state commit');axes[1,1].grid(alpha=.2)
    fig.suptitle('Complete 6 s cycle | authored VBD and one shared checkpoint')
    fig.savefig(directory/'mimic_behavior.png',dpi=160);plt.close(fig)
    result={'status':'FULL_CYCLE_BEHAVIOR_MEASURED','checkpoint_sha256':native['checkpoint_sha256'],'original_test_final':native['original_test_final'],'physical_seconds':6.,'metrics':metrics,'model_max_abs_coupling_error_m':float(abs(c).max()),'source_max_abs_coupling_error_m':float(abs(cr).max()),'teacher_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'native_trajectory_sha256':hashlib.sha256((directory/'mimic_default_360.npz').read_bytes()).hexdigest(),'teacher_reads_during_prediction':native['teacher_trajectory_reads'],'full_vbd_prediction_calls':native['full_vbd_prediction_calls'],'scope':'Default training-parameter development behavior comparison at identical physical times. RMS is a diagnostic, not a requirement for exact VBD replication or proof of learned causal benefit. Negative-pitch task is reported separately.'}
    (directory/'mimic_behavior.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
