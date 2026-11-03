"""Measure a controlled shear-modulus change in complete native recordings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stiff-run',type=Path,required=True)
    parser.add_argument('--soft-run',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    records=[];sources=[];configurations=[];coordinates=[]
    for path in (args.stiff_run,args.soft_run):
        run=json.loads(path.read_text());descriptor=Path(run['static_asset_descriptor'])
        if run['status']!='NATIVE_ASSET_INFERENCE_EXECUTED' or run['failure'] is not None:
            raise ValueError('Complete independent native inference required')
        if not run['learned_corrections_enabled'] or not run['all_model_tensor_values_unchanged']:
            raise ValueError('Unchanged shared neural weights required')
        if not run['headless']:raise ValueError('Headless controlled recordings without interactive forces required')
        if run['full_vbd_prediction_calls']!={'construct':0,'step':0} or run['teacher_trajectory_reads']:
            raise ValueError('No VBD or teacher during prediction')
        if digest(descriptor)!=run['static_asset_descriptor_sha256']:raise ValueError('Captured source changed')
        with np.load(descriptor,allow_pickle=False) as archive:
            source={k[8:]:archive[k].copy() for k in archive.files if k.startswith('source__')}
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as archive:
            points=archive['particle_q'].astype(float)
            if not np.array_equal(archive['physical_substep'],np.arange(run['physical_substeps']+1)):
                raise ValueError('Complete contiguous state recording required')
        if not np.array_equal(points[0],source['particle_q']):raise ValueError('Initial particle state differs')
        tets=source['tet_indices'];rest=source['particle_q'].astype(float)
        reference=(rest[tets[:,1:]]-rest[tets[:,:1]]).transpose(0,2,1)
        deformation=(points[:,tets[:,1:]]-points[:,tets[:,:1]]).transpose(0,1,3,2)@np.linalg.inv(reference)
        determinant=np.linalg.det(deformation)
        if not np.isfinite(deformation).all() or determinant.min()<=0:raise ValueError('Finite noninverted cells required for strain measurement')
        stretches=np.linalg.svd(deformation,compute_uv=False);logs=np.log(stretches);deviator=logs-logs.mean(-1,keepdims=True)
        records.append({'run_report':str(path.resolve()),'sha256':digest(path),'trajectory_sha256':digest(path.with_suffix('.npz')),
            'static_descriptor_sha256':digest(descriptor),'mu_Pa':float(source['tet_materials'][0,0]),
            'lambda_Pa':float(source['tet_materials'][0,1]),'minimum_determinant':float(determinant.min()),
            'minimum_principal_stretch':float(stretches.min()),'maximum_principal_stretch':float(stretches.max()),
            'recorded_deviatoric_log_strain_rms':float(np.sqrt(np.mean(np.sum(deviator**2,axis=-1)))),
            'physical_steps':run['physical_substeps'],'physical_dt':run['physical_dt'],'physical_seconds':run['physical_seconds'],
            'neural_calls':run['neural_response_calls'],'collision_queries':run['collision_queries'],
            'checkpoint_sha256':run['checkpoint_sha256'],'checkpoint_selected_step':run['checkpoint_selected_step']})
        sources.append(source);configurations.append(run['effective_model_configuration']);coordinates.append(points)
    if sources[0].keys()!=sources[1].keys() or configurations[0]!=configurations[1]:raise ValueError('Matched static fields and numerical policy required')
    changed=[key for key in sources[0] if not np.array_equal(sources[0][key],sources[1][key])]
    if changed!=['tet_materials']:raise ValueError('Only the authored tet material may change: '+str(changed))
    if not np.array_equal(sources[0]['tet_materials'][:,1:],sources[1]['tet_materials'][:,1:]):raise ValueError('Lambda and damping must match')
    if not np.all(sources[0]['tet_materials'][:,0]>sources[1]['tet_materials'][:,0]):raise ValueError('Every soft cell must have lower mu')
    for key in ('physical_steps','physical_dt','physical_seconds','neural_calls','collision_queries','checkpoint_sha256','checkpoint_selected_step'):
        if records[0][key]!=records[1][key]:raise ValueError('Matched inference budget and checkpoint required: '+key)
    response=records[1]['recorded_deviatoric_log_strain_rms']/records[0]['recorded_deviatoric_log_strain_rms']
    result={'status':'SAME_SHARED_WEIGHTS_CONTROLLED_SHEAR_MODULUS_RESPONSE_MEASURED','runs':records,
        'static_numeric_field_count':len(sources[0]),'changed_static_numeric_fields':changed,
        'softer_over_stiffer_deviatoric_log_strain_rms_ratio':response,'observed_lower_mu_has_larger_deviatoric_strain':response>1,
        'maximum_recorded_particle_position_difference_m':float(np.linalg.norm(coordinates[0]-coordinates[1],axis=-1).max()),
        'new_optimizer_updates':0,'new_training_admissions':0,'quality_accepted':False,'script_sha256':digest(Path(__file__)),
        'scope':'Offline measurement of a controlled headless recorded material pair. Equal lambda, damping, other captured model fields, h/K and shared weights are checked. Larger deformation here is an observation, not a general monotonicity theorem, comparison with a converged same-h teacher, all42 quality or realtime acceptance.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
