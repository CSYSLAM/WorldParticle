"""Review complete bundle load/hold/release behavior without trajectory matching."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-report',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output-prefix',type=Path,required=True);a=p.parse_args()
    target=a.output_prefix.with_suffix('.json')
    if target.exists():raise FileExistsError(target)
    import numpy as np
    import torch
    import warp as wp
    import newton.viewer
    from wp_vbd.official import make_example
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,_,_=make_example('cable.example_cable_bundle_hysteresis',reference=False,preserve_defaults=True)
    report=json.loads(a.native_report.read_text())
    assert report['demo']=='cable.example_cable_bundle_hysteresis'
    assert report['full_vbd_prediction_calls']==report['teacher_trajectory_reads']==0
    with np.load(a.native_report.with_suffix('.npz')) as data:
        steps=data['physical_substep'];pose=data['body_pose'].astype(float)
        stress=data['final_history__rod_stress'] if 'final_history__rod_stress' in data else None
    assert np.array_equal(steps,np.arange(report['physical_substeps']+1)) and np.isfinite(pose).all()
    with np.load(a.reference) as data:
        metadata=json.loads(str(data['metadata']));n=metadata['body_count'];com=data['body_com']
        ref_q=data['q'][:len(steps),:n];ref_x=data['x'][:len(steps),:n]
        pin_x=data['input_pin_x'][:len(steps)-1];pin_q=data['input_pin_q'][:len(steps)-1]
        rest=data['rest_pose'];fixed=metadata['prescribed_body_indices']
    def rotate(q,v):return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)
    ref_origin=ref_x-rotate(ref_q,com)
    q=pose[...,3:]/np.linalg.norm(pose[...,3:],axis=-1,keepdims=True)
    model_x=pose[...,:3]+rotate(q,com)
    command_error=float(np.linalg.norm(model_x[1:,fixed]-pin_x,axis=-1).max()) if len(steps)>1 else None
    command_angle=2*np.arccos(np.abs((q[1:,fixed]*pin_q).sum(-1)).clip(0,1))
    curves={};details={}
    for name,origin in (('model',pose[...,:3]),('reference',ref_origin)):
        ratio=[];straight=[]
        for bodies in example.cable_body_ids:
            points=origin[:,bodies];arc=np.linalg.norm(np.diff(points,axis=1),axis=-1).sum(-1)
            rest_arc=np.linalg.norm(np.diff(rest[bodies,:3],axis=0),axis=-1).sum()
            ratio.append(arc/rest_arc);straight.append(np.linalg.norm(points[:,-1]-points[:,0],axis=-1)/arc.clip(1e-12))
        curves[name+'_arc_ratio']=np.stack(ratio,-1);curves[name+'_straightness']=np.stack(straight,-1)
        details[name]={'final_arc_length_ratio':curves[name+'_arc_ratio'][-1].tolist(),
                       'final_straightness':curves[name+'_straightness'][-1].tolist(),
                       'whole_episode_arc_ratio_min_max':[float(np.min(ratio)),float(np.max(ratio))]}
    dt=metadata['dt'];hold_index=min(round(2/dt),len(steps)-1)
    prescribed_events=report.get('geometry_removal_event_steps',[])
    expected_events=[{'physical_step':r['input_index']+1,'bodies':r['bodies']} for r in metadata['geometry_removal_events']]
    model_ratio=curves['model_arc_ratio'];model_straight=curves['model_straightness']
    checks={'complete_six_second_episode':report['status']=='INFERENCE_EXECUTED' and report['physical_substeps']==metadata['teacher_substeps']==3600,
            'original_test_final_after_release':report['original_test_final']=='PASS',
            'four_authored_pose_commands_retained':command_error is not None and command_error<1e-5 and bool(command_angle.max()<1e-4),
            'declared_four_body_release_once':prescribed_events==expected_events,
            'whole_episode_lengths_plausible':bool(((model_ratio>.8)&(model_ratio<1.2)).all()),
            'load_hold_produces_visible_bending':bool(model_straight[hold_index].mean()<.98),
            'all_seven_retain_plausible_final_curvature':bool(((model_straight[-1]>.5)&(model_straight[-1]<.9)).all()),
            'nonzero_finite_accepted_Dahl_memory':stress is not None and bool(np.isfinite(stress).all()) and float(np.abs(stress).max())>0}
    result={'status':'FULL_BUNDLE_TASK_REVIEW_PASS' if all(checks.values()) else 'BUNDLE_TASK_REVIEW_REQUIRED',
            'checkpoint_sha256':report['checkpoint_sha256'],'checks':checks,'geometry':details,
            'maximum_prescribed_position_error_m':command_error,'maximum_prescribed_rotation_error_rad':float(command_angle.max()) if command_angle.size else None,
            'maximum_final_Dahl_stress':float(np.abs(stress).max()) if stress is not None else None,
            'body_COM_position_rms_difference_m_diagnostic':float(np.sqrt(np.square(model_x-ref_x).sum(-1).mean())),
            'runtime_model_config_overrides':report['runtime_model_config_overrides'],'new_optimizer_updates':0,'new_training_admissions':0,
            'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.native_report,a.native_report.with_suffix('.npz'),a.reference,Path(__file__))},
            'scope':'Complete authored load/hold/release, prescribed geometry, material lengths and retained curvature/memory. No exact trajectory requirement, general self-contact guarantee, parameter generalization or realtime claim.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    t=steps*dt
    for name,origin,style in (('model',pose[...,:3],'-'),('reference',ref_origin,'--')):
        for row,bodies in enumerate(example.cable_body_ids):
            axes[0,0].plot(origin[-1,bodies,0],origin[-1,bodies,1],style,color=f'C{row}',alpha=.8,label=name if row==0 else None)
            axes[0,1].plot(origin[-1,bodies,0],origin[-1,bodies,2],style,color=f'C{row}',alpha=.8,label=name if row==0 else None)
        axes[1,0].plot(t,curves[name+'_straightness'].mean(-1),label=name)
        axes[1,0].fill_between(t,curves[name+'_straightness'].min(-1),curves[name+'_straightness'].max(-1),alpha=.15)
        axes[1,1].plot(t,curves[name+'_arc_ratio'].mean(-1),label=name)
    axes[0,0].set(xlabel='X [m]',ylabel='Y [m]',title='Seven cables: final plan view')
    axes[0,1].set(xlabel='X [m]',ylabel='Z [m]',title='Final elevation')
    axes[1,0].set(xlabel='Time [s]',ylabel='End-to-end / arc length',title='Bending retained after release')
    axes[1,1].set(xlabel='Time [s]',ylabel='Arc / rest arc',title='Material length')
    for axis in axes[1]:
        for phase in (1.,2.):axis.axvline(phase,color='.5',linestyle=':')
    for axis in axes.flat:axis.legend()
    target.parent.mkdir(parents=True,exist_ok=True);figure.savefig(a.output_prefix.with_suffix('.png'),dpi=150);plt.close(figure)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
