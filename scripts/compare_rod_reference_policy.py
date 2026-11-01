"""Compare two offline reference cadences without trajectory matching gates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--original-tape',type=Path,required=True)
    p.add_argument('--fresh-reference',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import numpy as np
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.rod_contact_data import SOURCE_FIELDS
    manifest_path=a.original_tape/'manifest.json';manifest=json.loads(manifest_path.read_text())
    assert manifest['id']=='cable.example_cable_twist' and manifest.get('collision_refresh_policy','authored')=='authored'
    with np.load(a.fresh_reference,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']));n=meta['body_count'];fixed=meta['prescribed_body_indices']
        x=data['x'][:,:n];q=data['q'][:,:n];com=data['body_com'];joints=data['rod__joints']
        pin_x=data['input_pin_x'];pin_q=data['input_pin_q']
        source={key:data['source__'+key] for key in SOURCE_FIELDS if 'source__'+key in data}
    with np.load(a.original_tape/manifest['static']['path'],allow_pickle=False) as data:
        for key,value in source.items():assert np.array_equal(value,data['solver0__model__'+key]),key
    def rotate(q,v):return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)
    fresh_origin=x-rotate(q,com)
    original=[];commands_equal=True
    for index,(data,timing) in enumerate(read_tape(a.original_tape)):
        incoming=data['input__body_q'].astype(np.float64)
        if not original:
            initial=incoming.copy();initial[fixed]=source['body_q'][fixed];original.append(initial)
        original.append(data['output__body_q'].astype(np.float64))
        iq=incoming[fixed,3:];iq/=np.linalg.norm(iq,axis=-1,keepdims=True)
        ix=incoming[fixed,:3]+rotate(iq,com[fixed])
        commands_equal=commands_equal and np.array_equal(ix,pin_x[index]) and np.array_equal(iq,pin_q[index])
    original=np.stack(original);assert len(original)==len(fresh_origin)
    assert commands_equal, 'The endpoint commands changed with reference policy'
    original_q=original[...,3:];original_q/=np.linalg.norm(original_q,axis=-1,keepdims=True)
    original_x=original[...,:3]+rotate(original_q,com)
    details={};length=np.linalg.norm(source['body_q'][joints[:,1],:3]-source['body_q'][joints[:,0],:3],axis=-1)
    for name,origin in (('authored_cadence',original[...,:3]),('fresh_cadence',fresh_origin)):
        spacing=np.linalg.norm(origin[:,joints[:,1]]-origin[:,joints[:,0]],axis=-1)/length
        details[name]={'maximum_segment_origin_spacing_ratio':float(spacing.max()),'final_mean_body_origin_height_m':float(origin[-1,:,2].mean()),
                       'final_origin_bounds_m':[origin[-1].min(0).tolist(),origin[-1].max(0).tolist()]}
    checks={'source_asset_material_arrays_bitexact':True,'same_complete_episode':manifest['physical_vbd_calls']==meta['teacher_substeps'],
            'same_iteration_budget':manifest['solvers'][0]['configuration']['iterations']==meta['teacher_iterations'],
            'prescribed_commands_bitexact':commands_equal,'fresh_source_final_check':meta['reference_final_check']=='PASS',
            'original_spacing_within_source_ten_percent_tolerance':details['authored_cadence']['maximum_segment_origin_spacing_ratio']<1.1,
            'fresh_spacing_within_source_ten_percent_tolerance':details['fresh_cadence']['maximum_segment_origin_spacing_ratio']<1.1}
    result={'status':'PASS' if all(checks.values()) else 'REVIEW','checks':checks,'details':details,
            'policy_override':meta['teacher_collision_policy_override'],
            'body_COM_position_rms_difference_m_diagnostic_only':float(np.sqrt(np.square(original_x-x).sum(-1).mean())),
            'new_optimizer_updates':0,'new_training_admissions':0,'learned_model_prediction_calls':0,
            'source_sha256':{str(v):hashlib.sha256(v.read_bytes()).hexdigest() for v in (manifest_path,a.fresh_reference,Path(__file__))},
            'scope':'Explicit reference-policy comparison: unchanged assets/material/commands and source connectivity tolerance. Trajectory differences are diagnostics, not exact-match gates. Original task qualification and full learned-model behavior remain separate.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for name,points,style in (('authored cadence',original[...,:3],'-'),('fresh cadence',fresh_origin,'--')):
        axes[0].plot(np.arange(len(points))*meta['dt'],points[...,2].mean(-1),style,label=name)
        for cable in range(3):axes[1].plot(points[-1,cable*64:(cable+1)*64,0],points[-1,cable*64:(cable+1)*64,2],style,label=name if cable==0 else None)
    axes[0].set(xlabel='Physical time [s]',ylabel='Mean body origin height [m]');axes[1].set(xlabel='x [m]',ylabel='z [m]',title='Final cable configuration, x-z projection')
    for axis in axes:axis.legend()
    a.report.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.report.with_suffix('.png'),dpi=150);plt.close(fig)
    a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
