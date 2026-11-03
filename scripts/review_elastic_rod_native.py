"""Measure a complete independent mixed rollout against the offline teacher."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-report',type=Path,required=True);parser.add_argument('--tape',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    from wp_vbd.reference_tape import read_tape
    native=json.loads(args.run_report.read_text());teacher=json.loads((args.tape/'manifest.json').read_text())
    topology=teacher.get('self_topology_policy','original')
    if topology not in ('original','reciprocal-union'):raise ValueError('Unknown mixed reference topology profile')
    learned=native.get('learned_corrections_enabled',True)
    if not learned and native.get('neural_response_calls')!=0:raise ValueError('Physical ablation must prove zero neural response calls')
    if native['status']!='NATIVE_MIXED_INFERENCE_EXECUTED' or native['failure'] is not None:
        raise ValueError('A complete independent native inference run is required')
    if teacher['status']!='PHYSICAL_SUBSTEP_TRACE_READY':raise ValueError('Complete offline teacher required')
    count=teacher['physical_vbd_calls'];dt=teacher['dt']
    if native['physical_substeps']!=count or native['frames']!=teacher['frames_completed'] or native['physical_dt']!=dt:
        raise ValueError('Native and teacher clocks/complete lengths differ')
    if any(native['asset'][k]!=v for k,v in teacher['physical_parameters'].items()):raise ValueError('Physical parameters differ')
    if native['module_sha256']['elastic_rod_demo.py']!=teacher['factory_sha256']:raise ValueError('Mixed asset factories differ')
    if any(native['full_vbd_calls'].values()) or native['teacher_trajectory_reads'] or native['new_optimizer_updates']:
        raise ValueError('Inference was not independent')
    archive=args.run_report.with_suffix('.npz')
    with np.load(archive,allow_pickle=False) as data:
        steps=data['physical_substep'].copy();particles=data['particle_q'].astype(np.float64);bodies=data['body_q'].astype(np.float64)
    if not np.array_equal(steps,np.arange(count+1)):raise ValueError('Missing native accepted states')
    ref_particles=[];ref_bodies=[]
    for data,timing in read_tape(args.tape):
        if timing['sequence']!=len(ref_particles)-(bool(ref_particles)):
            raise ValueError('Teacher physical sequence changed')
        if not ref_particles:
            ref_particles.append(data['input__particle_q']);ref_bodies.append(data['input__body_q'])
        ref_particles.append(data['output__particle_q']);ref_bodies.append(data['output__body_q'])
    ref_particles=np.asarray(ref_particles,np.float64);ref_bodies=np.asarray(ref_bodies,np.float64)
    if not np.array_equal(particles[0],ref_particles[0]) or not np.array_equal(bodies[0],ref_bodies[0]):
        raise ValueError('Native and teacher initial poses differ')
    with np.load(args.tape/teacher['static']['path'],allow_pickle=False) as data:
        tets=data['solver0__model__tet_indices'].copy();dm=data['solver0__model__tet_poses'].astype(np.float64)
        mobile=data['solver0__model__particle_inv_mass']>0
    soft=np.unique(tets);cloth=np.setdiff1d(np.arange(particles.shape[1]),soft)
    groups={'softbody':soft[mobile[soft]],'cloth':cloth[mobile[cloth]]}
    errors={};curves={}
    for label,ids in groups.items():
        distance=np.linalg.norm(particles[:,ids]-ref_particles[:,ids],axis=-1)
        curves[label]=np.sqrt(np.mean(distance**2,axis=1))
        errors[label]={'rms_position_error_m':float(np.sqrt(np.mean(distance**2))),
            'maximum_position_error_m':float(distance.max()),'final_rms_position_error_m':float(curves[label][-1])}
    body_groups={'cable':native['asset']['rod_bodies'],'free_rigid':[native['asset']['free_body']],
                 'hinge':[native['asset']['hinge_body']]}
    q=bodies[...,3:];q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    rq=ref_bodies[...,3:];rq=rq/np.linalg.norm(rq,axis=-1,keepdims=True)
    angle=2*np.arccos(np.clip(np.abs(np.sum(q*rq,axis=-1)),0.,1.))
    for label,ids in body_groups.items():
        distance=np.linalg.norm(bodies[:,ids,:3]-ref_bodies[:,ids,:3],axis=-1)
        curves[label]=np.sqrt(np.mean(distance**2,axis=1))
        errors[label]={'rms_origin_position_error_m':float(np.sqrt(np.mean(distance**2))),
            'maximum_origin_position_error_m':float(distance.max()),
            'final_rms_origin_position_error_m':float(curves[label][-1]),
            'rms_orientation_error_degrees':float(np.degrees(np.sqrt(np.mean(angle[:,ids]**2))))}
    points=particles[:,tets];ds=np.stack([points[:,:,i]-points[:,:,0] for i in (1,2,3)],-1)
    determinant=np.linalg.det(ds@dm)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    args.report.parent.mkdir(parents=True,exist_ok=True);plot=args.report.with_suffix('.png')
    fig,ax=plt.subplots(figsize=(10,5))
    for label,curve in curves.items():ax.plot(steps*dt,curve*1000,label=label)
    label='Shared648 inference' if learned else 'Fixed-budget physical baseline'
    ax.set(xlabel='Physical time [s]',ylabel='RMS position error [mm]',
           title=f'{label} versus native VBD (reference topology: {topology})')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(plot,dpi=150);plt.close(fig)
    result={'status':'COMPLETE_NATIVE_MIXED_REFERENCE_ERRORS_MEASURED','frames':native['frames'],
        'physical_substeps':count,'physical_seconds':count*dt,'same_initial_poses_and_physical_parameters':True,
        'learned_corrections_enabled':learned,'reference_topology_policy':topology,
        'reference_topology_changed_from_original':topology!='original',
        'reference_native_iterations':teacher['native_solver_iterations'],
        'reference_self_contact_scope':teacher.get('source_self_contact_definition'),
        'errors_by_family':errors,'minimum_recorded_native_tet_determinant':float(determinant.min()),
        'finite_recorded_native_poses':bool(np.isfinite(particles).all() and np.isfinite(bodies).all()),
        'native_cpu_seconds':native['seconds'],'physical_to_wall_ratio':count*dt/native['seconds'],
        'new_optimizer_updates':0,'new_training_admissions':0,'plot':str(plot),
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.run_report,archive,args.tape/'manifest.json',plot,Path(__file__))},
        'scope':'Complete same-asset independent native trajectory errors against the explicitly identified production-budget VBD profile. Different topology profiles or declared numerical detection envelopes are not original-default quality improvements. No invented quality threshold, converged-teacher, GPU, realtime or new training claim.'}
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
