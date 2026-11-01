"""Review full driven-cable actuation, connectivity and material response."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-report',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output-prefix',type=Path,required=True);a=p.parse_args()
    target=a.output_prefix.with_suffix('.json')
    if target.exists():raise FileExistsError(target)
    import numpy as np
    import torch
    from wp_vbd import math3d as so3
    torch.set_num_threads(1)
    r=json.loads(a.native_report.read_text());assert r['demo']=='cable.example_cable_twist'
    assert r['teacher_trajectory_reads']==r['full_vbd_prediction_calls']==0
    with np.load(a.native_report.with_suffix('.npz'),allow_pickle=False) as data:
        steps=data['physical_substep'];pose=data['body_pose'].astype(np.float64)
    with np.load(a.reference,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']));n=meta['body_count'];fixed=meta['prescribed_body_indices']
        reference=data['x'][:len(steps),:n];reference_q=data['q'][:len(steps),:n];com=data['body_com']
        objects=data['rod__object_id'];joints=data['rod__joints'];rest=data['rest_pose']
    assert np.array_equal(steps,np.arange(r['physical_substeps']+1)) and np.isfinite(pose).all()
    q=pose[...,3:];q/=np.linalg.norm(q,axis=-1,keepdims=True)
    def rotate(q,v):return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)
    model=pose[...,:3]+rotate(q,com);reference_origin=reference-rotate(reference_q,com)
    rotation_error=so3.log(so3.multiply(torch.as_tensor(q[:,fixed]),so3.conjugate(torch.as_tensor(reference_q[:,fixed])))).norm(dim=-1).numpy()
    length=np.linalg.norm(rest[joints[:,1],:3]-rest[joints[:,0],:3],axis=-1)
    curves={};details={}
    for name,x,origin,rotation in (('model',model,pose[...,:3],q),('reference',reference,reference_origin,reference_q)):
        spacing=np.linalg.norm(origin[:,joints[:,1]]-origin[:,joints[:,0]],axis=-1)/length
        delta=so3.log(so3.multiply(torch.as_tensor(rotation[1:,fixed]),so3.conjugate(torch.as_tensor(rotation[:-1,fixed])))).norm(dim=-1).numpy()
        detail={'maximum_segment_origin_spacing_ratio':float(spacing.max()),'total_commanded_root_rotation_rad':delta.sum(0).tolist(),'objects':[]}
        for obj in np.unique(objects):
            selected=objects==obj;heights=x[:,selected,2].max(-1);mean=x[:,selected,2].mean(-1)
            curves[f'{name}_{obj}_height']=heights;curves[f'{name}_{obj}_mean_height']=mean
            detail['objects'].append({'object_id':int(obj),'initial_final_maximum_height_m':[float(heights[0]),float(heights[-1])],
                                      'initial_final_mean_height_m':[float(mean[0]),float(mean[-1])]})
        details[name]=detail
    checks={'complete_requested_six_seconds':r['status']=='INFERENCE_EXECUTED' and r['physical_substeps']==meta['teacher_substeps'],
            'original_test_final':r['original_test_final']=='PASS',
            'root_control_rotation_preserved':float(rotation_error.max())<.02,
            'fixed_root_positions_preserved':float(np.linalg.norm(model[:,fixed]-reference[:,fixed],axis=-1).max())<1e-4,
            'connected_cables_within_source_spacing_tolerance':details['model']['maximum_segment_origin_spacing_ratio']<1.1}
    for obj in np.unique(objects):
        a_model=curves[f'model_{obj}_height'];a_ref=curves[f'reference_{obj}_height'];rise=a_ref[-1]-a_ref[0]
        checks[f'object_{obj}_driven_lift_at_task_scale']=bool(rise<.02 or .2*rise<a_model[-1]-a_model[0]<5*rise)
    ref_final=np.asarray([v['initial_final_maximum_height_m'][-1] for v in details['reference']['objects']])
    model_final=np.asarray([v['initial_final_maximum_height_m'][-1] for v in details['model']['objects']])
    lo,hi=ref_final.argmin(),ref_final.argmax()
    checks['material_response_difference_preserved']=bool(ref_final[hi]-ref_final[lo]<.02 or model_final[hi]-model_final[lo]>.1*(ref_final[hi]-ref_final[lo]))
    result={'status':'FULL_DRIVEN_ROD_MOTION_REVIEW_PASS' if all(checks.values()) else 'DRIVEN_ROD_MOTION_REVIEW_REQUIRED',
            'checks':checks,'geometry_and_motion':details,'checkpoint_sha256':r['checkpoint_sha256'],
            'body_COM_position_rms_difference_m_diagnostic_only':float(np.sqrt(np.square(model-reference).sum(-1).mean())),
            'source_cache_reuse_requests_explicitly_overridden':r.get('source_cache_reuse_requests_overridden'),
            'new_optimizer_updates':0,'new_training_admissions':0,'teacher_reads_during_native_prediction':0,'offline_reference_reads':1,
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.native_report,a.native_report.with_suffix('.npz'),a.reference,Path(__file__))},
            'scope':'Broad driven motion, same endpoint controls, source connectivity tolerance and differing material response. No exact trajectory match gate, selected-training admission, other cache contract or realtime certification.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axis=plt.subplots(figsize=(9,5),constrained_layout=True)
    for obj in np.unique(objects):
        for name,style in (('model','-'),('reference','--')):axis.plot(steps*meta['dt'],curves[f'{name}_{obj}_height'],style,label=f'{name} cable {obj}')
    axis.set(xlabel='Physical time [s]',ylabel='Maximum cable COM height [m]',title='Driven cables: actuation and material response');axis.legend()
    target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output_prefix.with_suffix('.png'),dpi=150);plt.close(fig)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
