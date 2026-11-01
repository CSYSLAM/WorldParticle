"""Review one shared model under independently chosen rod stiffness factors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-prefix',type=Path,required=True);a=p.parse_args()
    target=a.output_prefix.with_suffix('.json')
    if target.exists():raise FileExistsError(target)
    import numpy as np
    import torch
    from wp_vbd import math3d as so3
    torch.set_num_threads(1)
    reference=ROOT/'reports/rod_gravity_v55/source_geometry_static_reference.json';fd=json.loads(reference.read_text())
    expected=np.array([-r['linear_static_mean_vertical_displacement_m'] for r in fd['source_geometry_finite_difference_results']])
    with np.load(ROOT/'.local/rod_branch_v43/y_junction_authored.npz') as data:
        com=torch.from_numpy(data['body_com']);mobile=data['mass']>0;fixed=data['mass']==0
    curves={};results=[];checks={};shas=set();inputs=[reference]
    cases=((.5,'y_half_stiffness_180_cpu'),(1.,'y_gravity_180_cpu'),(2.,'y_double_stiffness_180_cpu'))
    for scale,name in cases:
        path=ROOT/'reports/rod_gravity_v55'/(name+'.json');report=json.loads(path.read_text());inputs.extend((path,path.with_suffix('.npz')))
        assert report['full_vbd_prediction_calls']==report['teacher_trajectory_reads']==0
        assert report['applied_parameters']['stiffness_scale']==scale and report['runtime_model_config_overrides']['rod_gravity_material_ports']
        shas.add(report['checkpoint_sha256'])
        with np.load(path.with_suffix('.npz')) as data:
            steps=data['physical_substep'];pose=data['body_pose'].astype(np.float64);final=data['final_accepted_body_pose_float64']
        q=so3.normalize(torch.from_numpy(pose[...,3:]));x=torch.from_numpy(pose[...,:3])+so3.rotate(q,com)
        final_x=torch.from_numpy(final[:,:3])+so3.rotate(torch.from_numpy(final[:,3:]),com)
        curve=(x[:,mobile,2]-x[0,mobile,2]).mean(-1).numpy();sag=-float((final_x[mobile,2]-x[0,mobile,2]).mean())
        fixed_drift=float(np.linalg.norm(pose[:,fixed,:3]-pose[:1,fixed,:3],axis=-1).max())
        normalized_dot=(q[:,fixed]*q[:1,fixed]).sum(-1).abs().clamp(0,1)
        complete=report['status']=='INFERENCE_EXECUTED' and report['physical_substeps']==3600 and report['original_test_final']=='PASS'
        agreement=.95*expected.min()/scale<sag<1.05*expected.max()/scale
        checks[name]={'complete_episode_and_source_final':complete,'fixed_pose_preserved':fixed_drift<1e-4 and bool((1-normalized_dot).max()<1e-10),
                      'sag_within_five_percent_of_source_geometry_static_reference':bool(agreement)}
        curves[scale]=(steps*report['physical_seconds']/max(report['physical_substeps'],1),curve)
        results.append({'stiffness_scale':scale,'mean_final_sag_m':sag,'source_geometry_linear_static_range_m':(expected/scale).tolist(),
                        'maximum_fixed_position_drift_m':fixed_drift,'runtime_seconds':report['seconds']})
    ordered=[row['mean_final_sag_m'] for row in results]
    monotone=ordered[0]>ordered[1]>ordered[2]>0
    passed=monotone and len(shas)==1 and all(all(row.values()) for row in checks.values())
    result={'status':'Y_STIFFNESS_PARAMETER_REVIEW_PASS' if passed else 'Y_STIFFNESS_PARAMETER_REVIEW_REQUIRED',
            'checkpoint_sha256':next(iter(shas)) if len(shas)==1 else sorted(shas),'one_shared_checkpoint':len(shas)==1,
            'monotonic_softening_increases_sag':monotone,'checks':checks,'results':results,
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'source_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Three explicit stiffness factors on the same full Y asset and shared weights; 5% static-response comparison was declared before reading the two new runs. This scene has no loaded ground contacts, so it does not verify friction or broad material/asset generalization and does not waive production-budget visual differences.'}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for i,(scale,(time,curve)) in enumerate(curves.items()):
        axes[0].plot(time,-1000*curve,color=f'C{i}',label=f'K x {scale:g}')
        axes[0].axhspan(1000*expected.min()/scale,1000*expected.max()/scale,color=f'C{i}',alpha=.25)
    scales=np.linspace(.5,2,100);axes[1].plot(scales,1000*np.median(expected)/scales,'--',color='.5',label='Linear static reference')
    axes[1].scatter([r['stiffness_scale'] for r in results],1000*np.array(ordered),label='Shared model')
    axes[0].set(xlabel='Time [s]',ylabel='Mean gravity sag [mm]',title='Same weights, changed stiffness')
    axes[1].set(xlabel='Stiffness multiplier',ylabel='Final mean sag [mm]',title='Static parameter response')
    for axis in axes:axis.legend()
    target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output_prefix.with_suffix('.png'),dpi=150);plt.close(fig)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
