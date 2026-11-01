"""Offline compare controller-driven transport at the same physical time."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',default='shared_contact_observables_v29');args=p.parse_args()
    directory=ROOT/'reports'/args.stage;native=json.loads((directory/'conveyor_forces_180.json').read_text())
    assert native['original_test_final']=='PASS' and native['physical_substeps']==native['contact_exports']==360
    reference_path=ROOT/'.local/contact_observables_v29/conveyor_forces_authored.npz'
    with np.load(reference_path,allow_pickle=False) as archive:
        reference=archive['x'];q=archive['q'];com=archive['body_com'];metadata=json.loads(str(archive['metadata']))
        reference=reference-com-2*np.cross(q[...,:3],np.cross(q[...,:3],com)+q[...,3:]*com)
    with np.load(directory/'conveyor_forces_180.npz',allow_pickle=False) as archive:
        model=archive['body_pose'][...,:3];time=archive['physical_substep']*metadata['dt']
    count=len(reference);assert model.shape[1:]==reference.shape[1:] and count==241
    model=model[:count];time=time[:count]
    error=np.linalg.norm(model-reference,axis=-1);rms=np.sqrt(np.mean(error**2,axis=0))
    model_displacement=np.linalg.norm(model-model[:1],axis=-1);reference_displacement=np.linalg.norm(reference-reference[:1],axis=-1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for i in range(reference.shape[1]):
        color=plt.cm.tab20(i%20)
        axes[0].plot(reference[:,i,0],reference[:,i,1],color=color,alpha=.6,lw=1)
        axes[0].plot(model[:,i,0],model[:,i,1],color=color,ls='--',lw=1.5)
    axes[0].set(xlabel='x (m)',ylabel='y (m)',title='VBD solid / shared inference dashed, 0–2 s');axes[0].set_aspect('equal');axes[0].grid(alpha=.2)
    axes[1].plot(time,reference_displacement.mean(-1),color='#111827',label='VBD authored budget (10)')
    axes[1].plot(time,model_displacement.mean(-1),color='#2563eb',ls='--',label='Shared inference')
    axes[1].set(xlabel='Physical time (s)',ylabel='Mean distance from spawn (m)',title='Transport, not pose validity alone');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.suptitle('Native source controller consumes independently predicted contact forces')
    fig.savefig(directory/'conveyor_behavior.png',dpi=160);plt.close(fig)
    result={'status':'NATIVE_FORCE_FEEDBACK_TRANSPORT_MEASURED','checkpoint_sha256':native['checkpoint_sha256'],'native_physical_seconds':3.,'comparison_physical_seconds':2.,'original_test_final':'PASS','actual_contact_exports':360,'same_time_per_body_position_rms_m':rms.tolist(),'same_time_all_body_position_rms_m':float(np.sqrt(np.mean(error**2))),'same_time_model_min_max_travel_m':float(model_displacement.max(0).min()),'same_time_reference_min_max_travel_m':float(reference_displacement.max(0).min()),'native_three_second_task':native['conveyor_task'],'full_vbd_prediction_calls':native['full_vbd_prediction_calls'],'teacher_trajectory_reads_during_prediction':native['teacher_trajectory_reads'],'reference_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),'scope':'Offline development comparison on default training parameters. Actual online native controller uses this model\'s contact forces, with no teacher read or VBD solve. Reference covers 2 s, native task covers 3 s; only equal-time prefixes compared. No exact trajectory, new learning benefit, held-out parameter or realtime claim.'}
    (directory/'conveyor_behavior.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','same_time_all_body_position_rms_m','same_time_model_min_max_travel_m','same_time_reference_min_max_travel_m','native_three_second_task')},indent=2))


if __name__=='__main__':main()
