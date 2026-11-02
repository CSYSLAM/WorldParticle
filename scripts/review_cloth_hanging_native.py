"""Review a complete hanging task using shape, boundary and motion scales."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output-prefix',type=Path,required=True)
    args=parser.parse_args()
    target=args.output_prefix.with_suffix('.json')
    if target.exists():raise FileExistsError(target)
    import numpy as np
    report=json.loads(args.native_report.read_text())
    assert report['demo']=='cloth.example_cloth_hanging'
    assert report['full_vbd_prediction_calls']==report['teacher_trajectory_reads']==0
    with np.load(args.reference,allow_pickle=False) as data:
        metadata=json.loads(str(data['metadata']));n=metadata['particle_count']
        reference_x=data['x'][:,:n].copy();reference_v=data['v'][:,:n].copy()
        mobile=data['movable'][:n].copy();faces=data['triangles'].copy()
    with np.load(args.native_report.with_suffix('.npz'),allow_pickle=False) as data:
        steps=data['physical_substep'];x=data['particle_position'].astype(float)
        velocity=data['particle_velocity'].astype(float)
    assert np.array_equal(steps,np.arange(report['physical_substeps']+1))
    assert len(x)<=len(reference_x) and x.shape[1:]==reference_x.shape[1:]
    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=-1),axis=0)
    rest=np.linalg.norm(reference_x[0,edges[:,1]]-reference_x[0,edges[:,0]],axis=-1)
    # Bound memory independently of the number of recorded substeps.
    low,high=float('inf'),0.
    for first in range(0,len(x),64):
        ratio=np.linalg.norm(x[first:first+64,edges[:,1]]-x[first:first+64,edges[:,0]],axis=-1)/rest
        low=min(low,float(ratio.min()));high=max(high,float(ratio.max()))
    dt=metadata['dt'];witness=min(round(1/dt),len(x)-1)
    motion=float(np.linalg.norm(x[witness,mobile]-x[0,mobile],axis=-1).mean())
    drop=float((x[0,mobile,2]-x[-1,mobile,2]).mean())
    pin_error=float(np.abs(x[:,~mobile]-reference_x[:len(x),~mobile]).max())
    final_speed=float(np.linalg.norm(velocity[-1,mobile],axis=-1).max())
    checks={
        'complete_original_six_seconds':report['status']=='INFERENCE_EXECUTED' and report['physical_substeps']==metadata['teacher_substeps']==3600,
        'original_final_checks':report['original_test_final']=='PASS',
        'authored_particle_only_shape_eligibility':report.get('authored_shape_contact_feature_eligibility_preserved') is True and report.get('self_shape_full_surface') is False,
        'finite_state_and_velocity':bool(np.isfinite(x).all() and np.isfinite(velocity).all()),
        'prescribed_hanging_edge_held':pin_error<1e-6,
        'visible_mobile_response_by_one_second':motion>.2,
        'hangs_down_on_physical_scale':.2<drop<7.,
        'no_catastrophic_ground_penetration':float(x[:,:,2].min())>-.2,
        'material_edge_lengths_remain_plausible':low>.5 and high<2.,
        'no_final_speed_explosion':final_speed<5.,
    }
    result={'status':'FULL_CLOTH_HANGING_TASK_REVIEW_PASS' if all(checks.values()) else 'CLOTH_HANGING_TASK_REVIEW_REQUIRED',
            'checkpoint_sha256':report['checkpoint_sha256'],'checks':checks,
            'mean_mobile_displacement_at_one_second_m':motion,'final_mean_mobile_drop_m':drop,
            'reference_final_mean_mobile_drop_m':float((reference_x[0,mobile,2]-reference_x[-1,mobile,2]).mean()),
            'maximum_prescribed_pin_error_m':pin_error,'final_maximum_mobile_speed_m_s':final_speed,
            'whole_episode_minimum_height_m':float(x[:,:,2].min()),'whole_episode_edge_length_ratio_min_max':[low,high],
            'position_RMS_difference_m_diagnostic_only':float(np.sqrt(np.square(x-reference_x[:len(x)]).sum(-1).mean())),
            'maximum_active_self_rows_by_kind':report.get('maximum_active_self_rows_by_kind'),
            'new_training_admissions':0,'new_optimizer_updates':0,
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.native_report,args.native_report.with_suffix('.npz'),args.reference,Path(__file__))},
            'scope':'Full hanging, fixed edge, material scale, ground and stability checks. Thresholds were declared before reading the full model output. Pointwise pose matching is diagnostic only. Plot inspection and realtime remain separate.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    figure,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for label,xx,vv,style,color in (('model',x,velocity,'-','C0'),('reference',reference_x,reference_v,'--','C1')):
        time=np.arange(len(xx))*dt
        axes[0,0].plot(time,xx[:,mobile,2].mean(-1),style,label=label)
        axes[0,1].plot(time,np.linalg.norm(vv[:,mobile],axis=-1).max(-1),style,label=label)
        for axis,dimensions in ((axes[1,0],[0,2]),(axes[1,1],[1,2])):
            axis.add_collection(LineCollection(xx[-1][:,dimensions][edges],colors=color,linestyles=style,alpha=.25,label=label))
            axis.autoscale_view();axis.set_aspect('equal',adjustable='datalim')
    axes[0,0].set(xlabel='Time [s]',ylabel='Mobile mean height [m]')
    axes[0,1].set(xlabel='Time [s]',ylabel='Maximum mobile speed [m/s]')
    axes[1,0].set(xlabel='X [m]',ylabel='Z [m]',title='Final hanging shape')
    axes[1,1].set(xlabel='Y [m]',ylabel='Z [m]',title='Final transverse shape')
    for axis in axes.flat:axis.legend()
    target.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(args.output_prefix.with_suffix('.png'),dpi=150);plt.close(figure)
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
