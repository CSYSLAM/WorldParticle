"""Independent pendulum and friction response comparisons from native records."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--original-neural-directory',type=Path,default=ROOT/'reports/native_response_v273')
    parser.add_argument('--bounded-neural-directory',type=Path,default=ROOT/'reports/native_response_v276')
    args=parser.parse_args()
    if args.report.exists() or args.report.with_suffix('.png').exists():raise FileExistsError(args.report)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from wp_vbd.native_pair_geometry import world_shapes
    original=ROOT/'reports/native_response_v273';legacy=args.original_neural_directory.resolve();updated=args.bounded_neural_directory.resolve();records=[]
    neural_checkpoint=None;neural_step=None;paired_configs={}
    def read(path):
        nonlocal neural_checkpoint,neural_step
        run=json.loads(path.read_text());assert run['failure'] is None and run['physical_substeps']==120 and run['physical_seconds']==1.
        descriptor=Path(run['static_asset_descriptor']);assert digest(descriptor)==run['static_asset_descriptor_sha256']
        with np.load(descriptor,allow_pickle=False) as archive:source={k[8:]:archive[k].copy() for k in archive.files if k.startswith('source__')}
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as archive:pose=archive['body_q'].astype(float);assert np.array_equal(archive['physical_substep'],np.arange(121))
        reference=run.get('reference_only') is True
        assert run['full_vbd_prediction_calls']=={'construct':0,'step':0}
        if reference:assert run['offline_vbd_reference_calls']=={'construct':1,'step':120} and run['inactive_particle_self_contact_disabled']
        else:assert run['teacher_trajectory_reads']==0 and run['all_model_tensor_values_unchanged'] and run['neural_response_calls']==(480 if run['learned_corrections_enabled'] else 0)
        if not reference and run['learned_corrections_enabled']:
            if neural_checkpoint is None:neural_checkpoint=run['checkpoint_sha256'];neural_step=run['checkpoint_selected_step']
            assert run['checkpoint_sha256']==neural_checkpoint and run['checkpoint_selected_step']==neural_step
            configuration={k:v for k,v in run['effective_model_configuration'].items() if k!='protected_complete_response'}
            key=run['asset']['name']
            if key in paired_configs:assert configuration==paired_configs[key]
            else:paired_configs[key]=configuration
        records.append({'run_report':str(path.relative_to(ROOT)),'sha256':digest(path),'trajectory_sha256':digest(path.with_suffix('.npz')),
            'descriptor_sha256':digest(descriptor),'reference_only':reference,'physical_substeps':120,'wall_seconds':run['seconds']})
        return run,source,pose
    pendulum={};static=None
    paths={'Original NN':legacy/'pendulum_neural_cpu.json','Physical control':original/'pendulum_physical_cpu.json',
        'Bounded NN':updated/'pendulum_neural_cpu.json','Native VBD (80)':original/'pendulum_reference_fixed_cpu.json',
        'Native VBD (160)':original/'pendulum_reference_160_cpu.json'}
    for label,path in paths.items():
        run,source,pose=read(path)
        if static is None:static=source
        else:assert source.keys()==static.keys() and all(np.array_equal(v,static[k]) for k,v in source.items())
        q=pose[:,0,3:];angle=np.unwrap(2*np.arctan2(q[:,1],q[:,3]))-np.pi/2
        assert np.abs(q[:,[0,2]]).max()<1e-6
        # Rodrigues rotation of the actual authored child anchor.
        vector=np.broadcast_to(np.array([-.05,0.,0.]),(len(q),3));rotated=vector+2*np.cross(q[:,:3],np.cross(q[:,:3],vector)+q[:,3:]*vector)
        drift=np.linalg.norm(pose[:,0,:3]+rotated-np.array([0.,0.,.5]),axis=-1)
        pendulum[label]={'angle':angle,'maximum_anchor_drift_m':float(drift.max()),'checkpoint_sha256':run.get('checkpoint_sha256')}
    mass=float(static['body_mass'][0]);inertia=float(static['body_inertia'][0,1,1]);lever=.05;coefficient=mass*9.8*lever/(inertia+mass*lever**2)
    h=1/120;position=pendulum['Original NN']['angle'][0];velocity=0.;ideal=[position]
    for _ in range(120):
        trial=position+h*velocity
        for _ in range(12):trial-=(trial-position-h*velocity+h*h*coefficient*np.sin(trial))/(1+h*h*coefficient*np.cos(trial))
        velocity=(trial-position)/h;position=trial;ideal.append(position)
    native=pendulum['Native VBD (160)']['angle'];metrics={}
    for label,record in pendulum.items():
        error=record['angle']-native;metrics[label]={k:v for k,v in record.items() if k!='angle'}
        metrics[label].update(final_angle_from_down_rad=float(record['angle'][-1]),first_negative_peak_rad=float(record['angle'].min()),same_h_native160_angle_rms_rad=float(np.sqrt(np.mean(error**2))))
    convergence=float(np.max(np.abs(pendulum['Native VBD (80)']['angle']-native)));assert convergence<1e-4
    assert metrics['Bounded NN']['same_h_native160_angle_rms_rad']<metrics['Original NN']['same_h_native160_angle_rms_rad']
    slide={};slide_static={};mu_metrics={}
    for mu in ('01','08'):
        controls={}
        for label,path in [('Original NN',legacy/f'slide_mu{mu}_neural_cpu.json'),('Physical control',original/f'slide_mu{mu}_physical_cpu.json'),
            ('Bounded NN',updated/f'slide_mu{mu}_neural_cpu.json'),('Native VBD (80)',original/f'slide_mu{mu}_reference_cpu.json')]:
            run,source,pose=read(path)
            if mu not in slide_static:slide_static[mu]=source
            else:assert source.keys()==slide_static[mu].keys() and all(np.array_equal(v,slide_static[mu][k]) for k,v in source.items())
            controls[label]=pose[:,0,0]-pose[0,0,0]
            shapes=world_shapes(source,pose);assert len(shapes)==1
        slide[mu]=controls;mu_metrics[mu]={label:float(values[-1]) for label,values in controls.items()}
        assert all(controls[label][-1]>0 for label in controls)
    changed=[k for k,v in slide_static['01'].items() if not np.array_equal(v,slide_static['08'][k])]
    assert set(changed)=={'shape_material_mu','soft_contact_mu'}
    assert all(mu_metrics['01'][label]>mu_metrics['08'][label] for label in slide['01'])
    # Independently retain the historical832 default-policy regression. It is
    # distinct from the same-checkpoint candidate comparisons above.
    compatibility=ROOT/'reports/native_response_v276/default_compatibility_cpu.json'
    compatibility_run=json.loads(compatibility.read_text())
    with np.load(compatibility.with_suffix('.npz'),allow_pickle=False) as archive:compatible=archive['body_q'].copy()
    with np.load(original/'slide_mu01_neural_cpu.npz',allow_pickle=False) as archive:assert np.array_equal(compatible,archive['body_q'])
    assert not compatibility_run['effective_model_configuration'].get('protected_complete_response',False)
    assert compatibility_run['checkpoint_selected_step']==832 and compatibility_run['failure'] is None
    fig,axes=plt.subplots(1,3,figsize=(15,4.3));times=np.arange(121)*h
    for label,record in pendulum.items():
        if label=='Native VBD (80)':continue
        axes[0].plot(times,record['angle'],label=label)
    axes[0].plot(times,ideal,'--',linewidth=1,label='Ideal hinge, implicit Euler')
    axes[0].set(title='Isolated undriven pendulum',xlabel='Physical time (s)',ylabel='Angle from down (rad)');axes[0].legend(fontsize=7)
    for axis,mu in zip(axes[1:],('01','08')):
        for label,values in slide[mu].items():axis.plot(times,values,label=label)
        axis.set(title='Sliding box, friction '+('.1' if mu=='01' else '.8'),xlabel='Physical time (s)',ylabel='Horizontal travel (m)');axis.legend(fontsize=7)
    for axis in axes:axis.grid(alpha=.25)
    fig.suptitle(f'Same step{neural_step} weights; h=1/120 s; numerical response-policy comparison, no new training',fontsize=11)
    fig.tight_layout();args.report.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.report.with_suffix('.png'),dpi=155);plt.close(fig)
    result={'status':'ISOLATED_NATIVE_PENDULUM_AND_FRICTION_RESPONSES_MEASURED_CPU','inputs':records,
        'pendulum':metrics,'native80_vs160_maximum_angle_difference_rad':convergence,'ideal_hinge_linear_frequency_rad_s':float(np.sqrt(coefficient)),
        'friction_final_travel_m':mu_metrics,'friction_changed_static_numeric_fields':changed,
        'compared_shared_checkpoint_sha256':neural_checkpoint,'compared_shared_checkpoint_selected_step':neural_step,
        'original_and_bounded_effective_configurations_equal_except_response_policy':True,
        'default_policy_all121_recorded_body_poses_bitwise_equal_to_earlier_control':True,
        'historical_default_compatibility_report_sha256':digest(compatibility),
        'historical_default_compatibility_original_trajectory_sha256':digest(original/'slide_mu01_neural_cpu.npz'),
        'new_optimizer_updates':0,'new_training_admissions':0,'quality_accepted':False,'realtime_accepted':False,
        'script_sha256':digest(Path(__file__)),'scope':'Original/bounded neural pairs use the same recorded shared checkpoint and equal effective configurations except the response policy. Authored assets, source masses/inertias andh match the historical physical/native controls; those controls retain their separately recorded implementation/policies. Native80/160 convergence is checked for this pendulum only; reduced-coordinate implicit Euler is an ideal-hinge diagnostic. Historical832 default regression is separate. Better1s responses do not certify all42 demos, arbitrary materials or realtime.'}
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'status':result['status'],'pendulum':metrics,'friction':mu_metrics},indent=2))


if __name__=='__main__':main()
