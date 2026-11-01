"""Review original rest-shape cable tasks without a trajectory matching gate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report', type=Path, required=True); parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True); args = parser.parse_args()
    target = args.output_prefix.with_suffix('.json')
    if target.exists():raise FileExistsError(target)
    import numpy as np
    import torch
    import newton
    from wp_vbd.rod_rows import coordinates
    torch.set_num_threads(1)
    report=json.loads(args.native_report.read_text())
    assert report['demo']=='cable.example_cable_initial_rest_pose'
    assert report['full_vbd_prediction_calls']==report['teacher_trajectory_reads']==0
    with np.load(args.native_report.with_suffix('.npz'),allow_pickle=False) as data:
        steps=data['physical_substep'];pose=data['body_pose'].astype(np.float64)
    assert np.array_equal(steps,np.arange(report['physical_substeps']+1)) and np.isfinite(pose).all()
    with np.load(args.reference,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']));n=meta['body_count']
        ref_x=data['x'][:len(steps),:n];ref_q=data['q'][:len(steps),:n]
        com=data['body_com'];objects=data['rod__object_id'];ids=data['rod__joints']
        anchors=[data['rod__'+name] for name in ('anchor_p','anchor_c','anchor_qp','anchor_qc','rod_rest_bend','rod_rest_twist')]
        rest=data['rest_pose'];shape_body=data['source__shape_body'];shape_type=data['source__shape_type']
        shape_x=data['source__shape_transform'];scale=data['source__shape_scale']
    def rotate(q,v):return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)
    def multiply(a,b):return np.concatenate((a[...,3:]*b[...,:3]+b[...,3:]*a[...,:3]+np.cross(a[...,:3],b[...,:3]),a[...,3:]*b[...,3:]-(a[...,:3]*b[...,:3]).sum(-1,keepdims=True)),-1)
    q=pose[...,3:];q/=np.linalg.norm(q,axis=-1,keepdims=True)
    model_x=pose[...,:3]+rotate(q,com)
    ref_origin=ref_x-rotate(ref_q,com)
    length=np.linalg.norm(rest[ids[:,1],:3]-rest[ids[:,0],:3],axis=-1)
    curves={};details={}
    selected=(shape_body>=0)&(shape_type==int(newton.GeoType.CAPSULE));bodies=shape_body[selected]
    for name,origin,rotation,centers in (('model',pose[...,:3],q,model_x),('reference',ref_origin,ref_q,ref_x)):
        with torch.no_grad():
            strain=coordinates(torch.as_tensor(origin[:,ids]),torch.as_tensor(rotation[:,ids]),
                               *(torch.as_tensor(value) for value in anchors),pinned=True).numpy()
        point=origin[:,bodies]+rotate(rotation[:,bodies],shape_x[selected,:3])
        frame=multiply(rotation[:,bodies],shape_x[selected,3:])
        axis_z=1-2*(frame[...,0]**2+frame[...,1]**2)
        bottom=point[...,2]-np.abs(axis_z)*scale[selected,1]-scale[selected,0]
        curves[name+'_minimum_capsule_bottom_m']=bottom.min(-1)
        detail={'maximum_anchor_gap_over_rest_segment_spacing':float((np.linalg.norm(strain[...,:3],axis=-1)/length).max()),
                'maximum_ground_penetration_m':float(np.maximum(-bottom,0).max()),'final_ground_penetration_m':float(np.maximum(-bottom[-1],0).max()),'objects':[]}
        for obj in np.unique(objects):
            body=np.flatnonzero(objects==obj);rows=objects[ids[:,0]]==obj
            points=centers[:,body]
            arc=np.linalg.norm(np.diff(points,axis=1),axis=-1).sum(-1)
            straight=np.linalg.norm(points[:,-1]-points[:,0],axis=-1)/np.maximum(arc,1e-30)
            error=np.sqrt(np.square(strain[:,rows,3:]).mean((1,2)))
            curves[f'{name}_{obj}_straightness']=straight;curves[f'{name}_{obj}_angular_strain_rms']=error
            detail['objects'].append({'object_id':int(obj),'initial_final_chord_over_arc':[float(straight[0]),float(straight[-1])],
                                      'initial_final_angular_strain_rms':[float(error[0]),float(error[-1])]})
        details[name]=detail
    radius=float(scale[selected,0].max());checks={
        'complete_requested_six_second_episode':report['status']=='INFERENCE_EXECUTED' and report['physical_substeps']==meta['teacher_substeps'],
        'original_test_final':report['original_test_final']=='PASS',
        'anchor_gap_below_quarter_segment_length':details['model']['maximum_anchor_gap_over_rest_segment_spacing']<.25,
        'ground_penetration_at_task_scale':details['model']['maximum_ground_penetration_m']<=max(2*radius,3*details['reference']['maximum_ground_penetration_m']+1e-4)}
    for obj in np.unique(objects):
        model=curves[f'model_{obj}_straightness'];ref=curves[f'reference_{obj}_straightness']
        change=ref[-1]-ref[0]
        checks[f'object_{obj}_rest_shape_change_in_source_direction']=bool(abs(change)<.05 or np.sign(change)*(model[-1]-model[0])>.2*abs(change))
        error=curves[f'model_{obj}_angular_strain_rms']
        checks[f'object_{obj}_material_rest_error_reduces']=bool(error[-1]<.8*error[0])
    result={'status':'FULL_ROD_CONTACT_MOTION_REVIEW_PASS' if all(checks.values()) else 'ROD_CONTACT_MOTION_REVIEW_REQUIRED',
            'demo':report['demo'],'checkpoint_sha256':report['checkpoint_sha256'],'checks':checks,'geometry_and_shape':details,
            'body_COM_position_rms_difference_m_diagnostic_only':float(np.sqrt(np.square(model_x-ref_x).sum(-1).mean())),
            'offline_reference_reads':1,'teacher_reads_during_native_prediction':0,'new_optimizer_updates':0,'new_training_admissions':0,
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.native_report,args.native_report.with_suffix('.npz'),args.reference,Path(__file__))},
            'scope':'Extended six-second rest-shape tasks, connected anchors and ground geometry. Shape gates require task-scale change, not per-vertex trajectory agreement. This transfer review grants no selected training, other cable contract or realtime claim.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(3,1,figsize=(9,9),sharex=True,constrained_layout=True);time=steps*meta['dt']
    for obj in np.unique(objects):
        for name,style in (('model','-'),('reference','--')):
            axes[0].plot(time,curves[f'{name}_{obj}_straightness'],style,label=f'{name} object {obj}')
            axes[1].plot(time,curves[f'{name}_{obj}_angular_strain_rms'],style,label=f'{name} object {obj}')
    for name in ('model','reference'):axes[2].plot(time,curves[name+'_minimum_capsule_bottom_m'],label=name)
    axes[0].set(ylabel='Chord / arc',title='Rest-shape direction and magnitude');axes[1].set(ylabel='Angular strain RMS');axes[2].set(xlabel='Physical time [s]',ylabel='Lowest capsule point [m]')
    for axis in axes:axis.legend(fontsize=8)
    target.parent.mkdir(parents=True,exist_ok=True);figure.savefig(args.output_prefix.with_suffix('.png'),dpi=150);plt.close(figure)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
