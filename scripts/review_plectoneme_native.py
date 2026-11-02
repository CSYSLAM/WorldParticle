"""Measure and plot independent full self-coiling inference against VBD."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def rotate(q,v):
    import numpy as np
    return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)


def multiply(a,b):
    import numpy as np
    av,bv=a[...,:3],b[...,:3];aw,bw=a[...,3:],b[...,3:]
    return np.concatenate((aw*bv+bw*av+np.cross(av,bv),aw*bw-(av*bv).sum(-1,keepdims=True)),-1)


def segment_distance(a0,a1,b0,b1):
    """Exact segment minimum over an interior stationary point and four edges."""
    import numpy as np
    u,v,w=a1-a0,b1-b0,a0-b0
    a=(u*u).sum(-1);b=(u*v).sum(-1);c=(v*v).sum(-1);d=(u*w).sum(-1);e=(v*w).sum(-1)
    denominator=a*c-b*b;safe=np.maximum(denominator,1e-30)
    s=(b*e-c*d)/safe;t=(a*e-b*d)/safe
    interior=(denominator>1e-14*a*c)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    value=np.where(interior,((w+s[...,None]*u-t[...,None]*v)**2).sum(-1),np.inf)
    for ss,tt in [(0.,np.clip(e/np.maximum(c,1e-30),0,1)),(1.,np.clip((e+b)/np.maximum(c,1e-30),0,1)),
                  (np.clip(-d/np.maximum(a,1e-30),0,1),0.),(np.clip((b-d)/np.maximum(a,1e-30),0,1),1.)]:
        candidate=w+np.asarray(ss)[...,None]*u-np.asarray(tt)[...,None]*v
        value=np.minimum(value,(candidate*candidate).sum(-1))
    return np.sqrt(np.maximum(value,0.))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--plot',type=Path,required=True)
    parser.add_argument('--frame-stride',type=int,default=10)
    args=parser.parse_args()
    if args.report.exists() or args.plot.exists():raise FileExistsError('Keep complete task reviews immutable')
    if args.frame_stride<1:parser.error('Positive frame stride required')
    import numpy as np
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    native=json.loads(args.native_report.read_text());trajectory=args.native_report.with_suffix('.npz')
    assert native['status']=='INFERENCE_EXECUTED' and native['failure'] is None
    assert native['demo']=='cable.example_cable_plectoneme' and native['frames']==native['requested_frames']==780
    assert native['full_vbd_prediction_calls']==native['teacher_trajectory_reads']==native['new_optimizer_updates']==0
    assert native['applied_parameters']=={'stiffness_scale':1.,'damping_scale':1.,'friction':None}
    with np.load(trajectory,allow_pickle=False) as z:steps=z['physical_substep'];pose=z['body_pose'];velocity=z['body_velocity']
    with np.load(args.reference,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']));target_x=z['x'];target_q=z['q'];target_v=z['v'];target_w=z['omega']
    assert meta['official_demo']==native['demo'] and meta['teacher_frames']==780 and meta['reference_final_check']=='PASS'
    assert np.array_equal(steps,np.arange(meta['teacher_substeps']+1)) and len(steps)==6241
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    example,solvers,_=make_example(native['demo'],reference=False,preserve_defaults=True)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in offline review')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    assert example.sim_dt==meta['dt'] and all(meta['solver_configuration'].get(k)==v for k,v in solvers[0][1].items())
    model=example.model;n=model.body_count;com=model.body_com.numpy()
    predicted_q=pose[...,3:].astype(np.float64);predicted_q/=np.linalg.norm(predicted_q,axis=-1,keepdims=True)
    predicted_x=pose[...,:3]+rotate(predicted_q,com)
    target_x=target_x[:,:n];target_q=target_q[:,:n]
    reference_pose=np.concatenate((target_x-rotate(target_q,com),target_q),-1)
    reference_velocity=np.concatenate((target_v[:,:n],target_w[:,:n]),-1)
    assert np.max(np.abs(predicted_x[0]-target_x[0]))<1e-7
    capsule=np.flatnonzero(model.shape_type.numpy()==int(newton.GeoType.CAPSULE))
    owners=model.shape_body.numpy()[capsule];local=model.shape_transform.numpy()[capsule].astype(np.float64)
    scale=model.shape_scale.numpy()[capsule].astype(np.float64);assert len(capsule)==n==80
    assert np.array_equal(owners,np.arange(n)) and np.allclose(scale[:,0],example.cable_radius,rtol=1e-6)
    # Use the actual authored collision filter, including the excluded
    # topological neighbours, rather than judging adjacent capsules as self hits.
    filters={tuple(sorted(map(int,p))) for p in model.shape_collision_filter_pairs.pairs_array()}
    pairs=[(i,j) for i in range(n) for j in range(i+1,n) if (int(capsule[i]),int(capsule[j])) not in filters]
    ii,jj=np.asarray(pairs,dtype=np.int64).T;assert np.all(np.abs(ii-jj)>example.CONTACT_TOPOLOGICAL_FILTER_SPAN)
    types=model.joint_type.numpy();rods=np.flatnonzero(types==int(newton.JointType.ROD))
    parent=model.joint_parent.numpy()[rods];child=model.joint_child.numpy()[rods]
    ap=model.joint_X_p.numpy()[rods,:3];ac=model.joint_X_c.numpy()[rods,:3]
    sample=np.unique(np.r_[np.arange(0,len(steps),example.sim_substeps*args.frame_stride),steps[-1]])
    curves={};checks={};span=example.END_SEPARATION
    for label,pp,vv in [('model',pose,velocity),('vbd',reference_pose,reference_velocity)]:
        values=[]
        for index in sample:
            p=pp[index].astype(np.float64);q=p[:,3:];q=q/np.linalg.norm(q,axis=-1,keepdims=True)
            centers=p[owners,:3]+rotate(q[owners],local[:,:3]);sq=multiply(q[owners],local[:,3:])
            tangent=rotate(sq,np.broadcast_to([0.,0.,1.],centers.shape));a=centers-scale[:,1,None]*tangent;b=centers+scale[:,1,None]*tangent
            distance=segment_distance(a[ii],b[ii],a[jj],b[jj]);diameter=scale[ii,0]+scale[jj,0]
            gap=np.linalg.norm(p[parent,:3]+rotate(q[parent],ap)-p[child,:3]-rotate(q[child],ac),axis=-1)
            values.append({'time_s':float(index*meta['dt']),'out_of_plane_rms_percent_span':float(100*np.sqrt(np.mean(centers[:,1]**2))/span),
                'minimum_nonfiltered_capsule_axis_distance_diameters':float(np.min(distance/diameter)),
                'maximum_sampled_capsule_overlap_percent_diameter':float(100*np.maximum(0,1-distance/diameter).max()),
                'maximum_rod_anchor_gap_percent_segment':float(100*gap.max()/example.segment_length)})
        example.state_0.body_q.assign(pp[-1].astype(np.float32));example.state_0.body_qd.assign(vv[-1].astype(np.float32))
        try:example.test_final();checks[label]='PASS'
        except AssertionError as e:checks[label]='FAIL: '+str(e)
        curves[label]=values
    error=np.linalg.norm(predicted_x-target_x,axis=-1)
    report={'status':'FULL_PLECTONEME_MEASURED_NOT_QUALITY_CERTIFIED','demo':native['demo'],'physical_seconds':float(steps[-1]*meta['dt']),
        'original_sanity_final_checks':checks,'checkpoint_sha256':native['checkpoint_sha256'],
        'all_step_body_COM_RMSE_m':float(np.sqrt(np.mean(error**2))),'all_step_body_COM_RMSE_percent_end_span':float(100*np.sqrt(np.mean(error**2))/span),
        'maximum_body_COM_error_m':float(error.max()),'sampled_geometry_curves':curves,'sampled_geometry_frame_stride':args.frame_stride,
        'nonfiltered_capsule_pairs_per_sample':len(pairs),'end_counter_twist_turns':example.TWIST_TURNS,
        'native_report_sha256':hashlib.sha256(args.native_report.read_bytes()).hexdigest(),'native_trajectory_sha256':hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        'reference_sha256':hashlib.sha256(args.reference.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'scope':'Offline same-asset/same-h review after autonomous inference. Original final check is only finite/bounded sanity. Nonfiltered capsule separation is exact at sampled configurations, not continuous CCD or all-time nonpenetration. Shape/phase differences and model utility need explicit assessment; no automatic quality or realtime certification.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure=plt.figure(figsize=(15,9),constrained_layout=True)
    for index,(key,label) in enumerate([('out_of_plane_rms_percent_span','Out-of-plane RMS (% end span)'),
        ('minimum_nonfiltered_capsule_axis_distance_diameters','Minimum nonfiltered distance / diameter'),
        ('maximum_rod_anchor_gap_percent_segment','Maximum rod anchor gap (% segment)')]):
        axis=figure.add_subplot(2,3,index+1)
        for name in curves:axis.plot([r['time_s'] for r in curves[name]],[r[key] for r in curves[name]],label='Shared648 '+native['checkpoint_sha256'][:8] if name=='model' else 'Original VBD')
        axis.set_xlabel('Physical time (s)');axis.set_ylabel(label);axis.grid(alpha=.3);axis.legend()
    all_points=np.concatenate((pose[...,:3].reshape(-1,3),reference_pose[...,:3].reshape(-1,3)))
    center=(all_points.max(0)+all_points.min(0))/2;half=.55*np.ptp(all_points,axis=0).max()
    for k,time in enumerate((6.,10.,13.)):
        axis=figure.add_subplot(2,3,k+4,projection='3d');index=min(int(round(time/meta['dt'])),len(steps)-1)
        for name,pp in [('model',pose),('vbd',reference_pose)]:axis.plot(*pp[index,:,:3].T,label='Shared648' if name=='model' else 'Original VBD',linewidth=1.2)
        axis.set_title(f'{time:g} seconds');axis.set_xlim(center[0]-half,center[0]+half);axis.set_ylim(center[1]-half,center[1]+half);axis.set_zlim(center[2]-half,center[2]+half);axis.set_box_aspect((1,1,1));axis.legend()
    args.plot.parent.mkdir(parents=True,exist_ok=True);figure.savefig(args.plot,dpi=160);plt.close(figure)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='sampled_geometry_curves'},indent=2))


if __name__=='__main__':main()
