"""Compare a controlled Lamé-parameter pair across NN, physical and VBD runs."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path,mode):
    run=json.loads(path.read_text());reference=mode=='reference'
    expected='OFFLINE_NATIVE_ASSET_REFERENCE_GENERATED' if reference else 'NATIVE_ASSET_INFERENCE_EXECUTED'
    if run['status']!=expected or run['failure'] is not None:raise ValueError('Complete actual material control required')
    if run['new_optimizer_updates']!=0 or run['new_training_admissions']!=0:raise ValueError('Fixed-weight inference control required')
    if run['full_vbd_prediction_calls']!={'construct':0,'step':0}:raise ValueError('No VBD in model prediction')
    if reference:
        if run['reference_only'] is not True or run['neural_model_constructed_or_loaded'] is not False:raise ValueError('Explicit offline reference required')
        if run['source_constructor_changed_numeric_fields']:raise ValueError('Reference constructor changed asset fields')
    else:
        if run['device']!='cpu' or run['teacher_trajectory_reads']!=0 or run['all_model_tensor_values_unchanged'] is not True:
            raise ValueError('Independent unchanged CPU model required')
        if run['learned_corrections_enabled']!=(mode=='neural'):raise ValueError('Neural and physical controls swapped')
        if run['neural_response_calls']!=(4*run['physical_substeps'] if mode=='neural' else 0):raise ValueError('Actual matched four-round response counts required')
    descriptor=Path(run['static_asset_descriptor'])
    if digest(descriptor)!=run['static_asset_descriptor_sha256']:raise ValueError('Captured material asset changed')
    with np.load(descriptor,allow_pickle=False) as a:
        metadata=json.loads(str(a['metadata']));source={k[8:]:a[k].copy() for k in a.files if k.startswith('source__')}
    if metadata['schema']!='native_shared_asset_static_v250' or metadata['provenance']!=run['asset'] or metadata['scene_contract']!=run['scene_contract']:
        raise ValueError('Captured material source ownership mismatch')
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as a:
        points=a['particle_q'].astype(float);pose=a['body_q'].astype(float);steps=a['physical_substep']
    if len(points)!=run['physical_substeps']+1 or len(pose)!=len(points) or not np.array_equal(steps,np.arange(len(points))):
        raise ValueError('Complete contiguous physical recording required')
    if not np.isfinite(points).all() or not np.isfinite(pose).all():raise ValueError('Nonfinite material control')
    if not np.array_equal(points[0],source['particle_q']) or not np.array_equal(pose[0],source['body_q']):raise ValueError('Initial physical states changed')
    tets=source['tet_indices'];rest=source['particle_q'].astype(float)
    dm=(rest[tets[:,1:]]-rest[tets[:,:1]]).transpose(0,2,1)
    deformation=(points[:,tets[:,1:]]-points[:,tets[:,:1]]).transpose(0,1,3,2)@np.linalg.inv(dm)
    j=np.linalg.det(deformation);weight=np.abs(np.linalg.det(dm));volume=(j*weight).sum(-1)/weight.sum()
    stretch=np.linalg.svd(deformation,compute_uv=False)
    metrics={'minimum_local_volume_ratio':float(j.min()),'minimum_total_signed_volume_ratio':float(volume.min()),
        'final_total_signed_volume_ratio':float(volume[-1]),'inverted_tet_state_rows':int((j<=0).sum()),
        'minimum_principal_stretch':float(stretch.min()),'maximum_principal_stretch':float(stretch.max()),
        'rms_log_principal_stretch':float(np.sqrt(np.mean(np.log(np.maximum(stretch,1e-300))**2)))}
    return run,source,points,pose,volume,j.min(-1),metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=Path('reports/native_asset_rollout_v251'))
    parser.add_argument('--variant',type=Path,default=Path('reports/native_asset_material_v253'))
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists() or args.report.with_suffix('.png').exists():raise FileExistsError(args.report)
    results={};fig,axes=plt.subplots(1,2,figsize=(11.5,4.5));curves=[]
    for mode,color in [('neural','#327ab3'),('physical','#b67928'),('reference','#328354')]:
        paths=[args.baseline/f'{mode}_60frames_cpu.json',args.variant/f'stiff_{mode}_cpu.json']
        records=[load(p,mode) for p in paths];base,variant=records
        br,bs,bp,bq,*_=base;vr,vs,vp,vq,*_=variant
        if br['physical_substeps']!=vr['physical_substeps'] or br['physical_dt']!=vr['physical_dt'] or br['scene_contract']!=vr['scene_contract']:
            raise ValueError('Same physical timestep, duration and contract required')
        expected=deepcopy(br['asset']['resolved_spec']);expected['objects'][1]['material'].update(mu=1000,**{'lambda':1000})
        if br['asset']['resolved_spec']['objects'][1]['material']['mu']!=100 or br['asset']['resolved_spec']['objects'][1]['material']['lambda']!=100 or expected!=vr['asset']['resolved_spec']:
            raise ValueError('Only the two declared Lamé parameters may change')
        if bs.keys()!=vs.keys():raise ValueError('Native input field sets changed')
        changed=[k for k in bs if not np.array_equal(bs[k],vs[k])]
        if changed!=['tet_materials']:raise ValueError('Unexpected native material field changes: '+str(changed))
        expected=bs['tet_materials'].copy();expected[:,:2]=1000
        if not np.array_equal(vs['tet_materials'],expected):raise ValueError('Unexpected material damping or elastic parameter change')
        if mode!='reference':
            for k in ('checkpoint_sha256','checkpoint_selected_step','effective_model_configuration','implementation_sha256','script_sha256'):
                if br[k]!=vr[k]:raise ValueError('Inference code, policy or weights changed: '+k)
        elif br['iterations']!=vr['iterations']:raise ValueError('Reference iterations changed')
        lower,upper=base[-1],variant[-1]
        directions={'minimum_local_volume_ratio_increases':upper['minimum_local_volume_ratio']>lower['minimum_local_volume_ratio'],
            'minimum_total_volume_ratio_increases':upper['minimum_total_signed_volume_ratio']>lower['minimum_total_signed_volume_ratio'],
            'rms_log_strain_decreases':upper['rms_log_principal_stretch']<lower['rms_log_principal_stretch']}
        soft=np.unique(bs['tet_indices']);difference=vp[:,soft]-bp[:,soft]
        results[mode]={'baseline_metrics':lower,'stiff_metrics':upper,'direction_observations':directions,
            'only_native_numeric_field_changed':changed,'soft_particle_trajectory_rms_change_m':float(np.sqrt(np.mean(difference**2))),
            'unchanged_checkpoint_sha256':None if mode=='reference' else br['checkpoint_sha256'],
            'recordings':[{'run_report':str(p),'run_report_sha256':digest(p),'trajectory_sha256':digest(p.with_suffix('.npz')),
                'descriptor_sha256':digest(p.with_suffix('.asset.npz'))} for p in paths]}
        for index,record in enumerate(records):
            run,source,points,pose,volume,local,metrics=record;time=np.arange(len(points))*run['physical_dt']
            label=f'{mode}, mu=lambda={100 if index==0 else 1000} Pa';style='--' if index==0 else '-'
            axes[0].plot(time,local,color=color,linestyle=style,label=label,linewidth=1.2)
            axes[1].plot(time,volume,color=color,linestyle=style,label=label,linewidth=1.2)
    for axis,title in zip(axes,('Worst local tetrahedron volume ratio','Total signed soft volume / rest volume')):
        axis.set(xlabel='Recorded physical time (s)',ylabel='Volume ratio',title=title);axis.grid(alpha=.25);axis.legend(fontsize=7)
    fig.suptitle('Actual fixed-weight material control; only two elastic parameters changed');fig.tight_layout()
    args.report.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.report.with_suffix('.png'),dpi=160);plt.close(fig)
    result={'status':'PAIRED_NATIVE_ASSET_LAME_RESPONSE_MEASURED','results':results,
        'parameter_changes':{'mu_Pa':[100,1000],'lambda_Pa':[100,1000]},'new_optimizer_updates':0,'new_training_admissions':0,
        'quality_accepted':False,'parameter_generalization_accepted':False,
        'script_sha256':digest(Path(__file__)),'scope':'Actual same-asset, same-horizon paired CPU trajectories with one fixed shared checkpoint and matched physical/reference controls. Direction observations concern this one pair; no new training, global convergence, all parameters/assets, complete nonpenetration or realtime acceptance.'}
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'observed_directions':{k:v['direction_observations'] for k,v in results.items()}},indent=2))


if __name__=='__main__':main()
