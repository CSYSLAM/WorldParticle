"""Compare complete independent buckling inference with authored VBD data."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def rotate(q,v):
    import numpy as np
    return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--plot',type=Path,required=True)
    parser.add_argument('--stride',type=int,default=30,help='Native frames between independent shape/link measurements')
    args=parser.parse_args()
    if args.report.exists() or args.plot.exists():raise FileExistsError('Keep previous task reviews immutable')
    if args.stride<1:parser.error('Positive frame stride required')
    import numpy as np
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    native=json.loads(args.native_report.read_text())
    with np.load(args.reference,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']));teacher_x=data['x'];teacher_q=data['q'];teacher_v=data['v'];teacher_w=data['omega']
    trajectory=args.native_report.with_suffix('.npz')
    with np.load(trajectory,allow_pickle=False) as data:
        steps=data['physical_substep'];poses=data['body_pose'];velocities=data['body_velocity']
    demo='vbd.example_cable_twist_buckling'
    assert native['demo']==meta['official_demo']==demo and meta['reference_final_check']=='PASS'
    assert native['full_vbd_prediction_calls']==native['teacher_trajectory_reads']==native['new_optimizer_updates']==0
    assert native['applied_parameters']=={'stiffness_scale':1.,'damping_scale':1.,'friction':None}
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip()==meta['newton_sha']
    assert native['frames']==native['requested_frames']==meta['teacher_frames']==630
    assert np.array_equal(steps,np.arange(meta['teacher_substeps']+1)) and int(steps[-1])==native['physical_substeps']
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,solvers,_=make_example(demo,reference=False,preserve_defaults=True)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden during independent task review')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    assert example.sim_dt==meta['dt'] and all(meta['solver_configuration'].get(key)==value for key,value in solvers[0][1].items())
    assert meta['solver_configuration']['free_joint_type']==int(newton.JointType.FREE)
    assert meta['solver_configuration']['rod_joint_type']==int(newton.JointType.ROD)
    n=example.model.body_count;com=example.model.body_com.numpy();length=example.cable_length
    predicted_q=poses[...,3:].astype(np.float64);predicted_q/=np.linalg.norm(predicted_q,axis=-1,keepdims=True)
    predicted_x=poses[...,:3]+rotate(predicted_q,com)
    target_x,target_q=teacher_x[:,:n],teacher_q[:,:n]
    assert np.max(np.abs(predicted_x[0]-target_x[0]))<1e-7 and np.max(np.abs(predicted_q[0]-target_q[0]))<1e-7
    reference_pose=np.concatenate((target_x-rotate(target_q,com),target_q),-1)
    reference_velocity=np.concatenate((teacher_v[:,:n],teacher_w[:,:n]),-1)
    position_error=np.linalg.norm(predicted_x-target_x,axis=-1)
    angle=2*np.arccos(np.clip(np.abs((predicted_q*target_q).sum(-1)),0.,1.))
    frame_indices=np.arange(0,len(steps),example.sim_substeps)
    sample_indices=np.unique(np.r_[frame_indices[::args.stride],int(steps[-1])])
    curves={name:[] for name in ('model','vbd')};final_checks={}
    for name,pose,velocity in [('model',poses,velocities),('vbd',reference_pose,reference_velocity)]:
        for index in sample_indices:
            example.state_0.body_q.assign(pose[index].astype(np.float32));example.state_0.body_qd.assign(velocity[index].astype(np.float32))
            example.sim_time=float(index*example.sim_dt);example.frame_index=int(index//example.sim_substeps)
            value={**example.metrics(),**example.link_metrics(),'time_s':example.sim_time}
            curves[name].append(value)
        try:example.test_final();final_checks[name]='PASS'
        except AssertionError as error:final_checks[name]='FAIL: '+str(error)
    assert final_checks['vbd']=='PASS','Reconstructed original teacher must retain its original final check'
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    result={'status':'COMPLETE_NATIVE_BUCKLING_REVIEWED','demo':demo,'checkpoint_sha256':native['checkpoint_sha256'],
            'native_original_final_check':native['original_test_final'],'independent_final_checks':final_checks,
            'physical_seconds':float(steps[-1]*meta['dt']),'physical_calls':int(steps[-1]),'teacher_iterations':meta['teacher_iterations'],
            'reference_length_m':length,'all_step_body_COM_RMSE_m':float(np.sqrt(np.mean(position_error**2))),
            'all_step_body_COM_RMSE_percent_L':float(100*np.sqrt(np.mean(position_error**2))/length),
            'maximum_body_COM_error_m':float(position_error.max()),'all_step_orientation_RMSE_rad':float(np.sqrt(np.mean(angle**2))),
            'frame_COM_RMSE_percent_L':(100*np.sqrt(np.mean(position_error[frame_indices]**2,axis=-1))/length).tolist(),
            'frame_time_s':(frame_indices*meta['dt']).tolist(),'sampled_original_metrics':curves,
            'native_report_sha256':sha(args.native_report),'native_trajectory_sha256':sha(trajectory),'reference_sha256':sha(args.reference),
            'script_sha256':sha(Path(__file__)),'full_vbd_prediction_calls':0,'new_optimizer_updates':0,'new_training_admissions':0,
            'scope':'Offline independent same-asset/same-h original metrics and trajectory comparison after inference. Teacher data is read only by this review. Original final checks and sampled curves do not certify all continuous contacts, material generalization or realtime. Concurrent CPU/GPU work makes wall time unsuitable for a fair speed comparison.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    specifications=[('max_lateral_motion_pct_l','Lateral motion (% L)'),('roll_profile_range_turns','Material roll range (turns)'),
                    ('link_error_turns','Command - (Tw + Wr), turns'),('max_segment_stretch','Maximum segment stretch')]
    for axis,(key,label) in zip(axes.flat,specifications):
        for name in curves:
            axis.plot([v['time_s'] for v in curves[name]],[v[key] for v in curves[name]],label='Shared648 '+native['checkpoint_sha256'][:8] if name=='model' else 'Original VBD')
        axis.set_xlabel('Physical time (s)');axis.set_ylabel(label);axis.grid(alpha=.3);axis.legend()
    args.plot.parent.mkdir(parents=True,exist_ok=True);figure.savefig(args.plot,dpi=170);plt.close(figure)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ('sampled_original_metrics','frame_COM_RMSE_percent_L','frame_time_s')},indent=2))


if __name__=='__main__':main()
