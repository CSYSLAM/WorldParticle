"""Measure geometry and deformation of an actual recorded native rollout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def crossings(points,faces):
    """Strict transverse nonadjacent face crossings at recorded states only."""
    pairs=np.array([(a,b) for a in range(len(faces)) for b in range(a+1,len(faces))
                    if not set(faces[a])&set(faces[b])],dtype=int).reshape(-1,2)
    counts=np.zeros(len(points),dtype=int)
    if not len(pairs):return counts,len(pairs)
    hit=np.zeros((len(points),len(pairs)),dtype=bool)
    for first,second in ((0,1),(1,0)):
        a=points[:,faces[pairs[:,first]]];b=points[:,faces[pairs[:,second]]]
        direction=np.roll(a,-1,axis=2)-a
        edge1=b[:,:,1]-b[:,:,0];edge2=b[:,:,2]-b[:,:,0]
        h=np.cross(direction,edge2[:,:,None]);det=np.einsum('kpei,kpi->kpe',h,edge1)
        good=np.abs(det)>1e-16;inverse=np.divide(1.,det,out=np.zeros_like(det),where=good)
        s=a-b[:,:,None,0];u=inverse*np.einsum('kpei,kpei->kpe',s,h)
        q=np.cross(s,edge1[:,:,None]);v=inverse*np.einsum('kpei,kpei->kpe',direction,q)
        t=inverse*np.einsum('kpi,kpei->kpe',edge2,q)
        valid=good&(u>1e-8)&(v>1e-8)&(u+v<1-1e-8)&(t>1e-8)&(t<1-1e-8)
        hit|=valid.any(-1)
    return hit.sum(-1),len(pairs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True,help='Qualified same-asset source descriptor, used only for measurement')
    recording=parser.add_mutually_exclusive_group(required=True)
    recording.add_argument('--run-report',type=Path)
    recording.add_argument('--teacher-tape',type=Path,help='Actual offline reference trace, distinctly labeled as reference')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    with np.load(args.data,allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata']));source={k.removeprefix('source__'):archive[k] for k in archive.files if k.startswith('source__')}
    if metadata['contract']!='elastic_rod_surface_joint_self_contact_v222':raise ValueError('Explicit native mixed descriptor required')
    if args.run_report is not None:
        authority=args.run_report;recording_kind='independent_shared_model_native_run'
        run=json.loads(authority.read_text())
        if run['status']!='NATIVE_MIXED_INFERENCE_EXECUTED' or run.get('failure') is not None:
            raise ValueError('Actual complete native run required')
        if any(run['asset'].get(k)!=v for k,v in metadata['physical_parameters'].items()):raise ValueError('Same physical asset parameters required')
        with np.load(args.run_report.with_suffix('.npz'),allow_pickle=False) as archive:
            points=archive['particle_q'].astype(float);pose=archive['body_q'].astype(float);steps=archive['physical_substep']
        dt=run['physical_dt'];substeps=run['physical_substeps'];seconds=run['physical_seconds']
        trajectory_sha=digest(args.run_report.with_suffix('.npz'))
    else:
        authority=args.teacher_tape/'manifest.json';recording_kind='offline_native_VBD_reference_trace'
        if digest(authority)!=metadata['source_trace_manifest_sha256']:raise ValueError('Reference trace and measurement descriptor differ')
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
        from wp_vbd.reference_tape import read_tape
        particles=[];bodies_recorded=[]
        for fields,_ in read_tape(args.teacher_tape):
            if not particles:
                particles.append(fields['input__particle_q']);bodies_recorded.append(fields['input__body_q'])
            particles.append(fields['output__particle_q']);bodies_recorded.append(fields['output__body_q'])
        points=np.asarray(particles,dtype=float);pose=np.asarray(bodies_recorded,dtype=float);steps=np.arange(len(points))
        dt=metadata['dt'];substeps=len(points)-1;seconds=substeps*dt;trajectory_sha=None
    if len(points)!=metadata['teacher_substeps']+1:raise ValueError('Complete same-duration asset recording required')
    if len(points)!=substeps+1 or not np.array_equal(steps,np.arange(len(points))):raise ValueError('Contiguous actual recorded states required')
    if not np.array_equal(points[0],source['particle_q']) or not np.array_equal(pose[0],source['body_q']):raise ValueError('Initial native asset differs')
    if not np.isfinite(points).all() or not np.isfinite(pose).all():raise ValueError('Nonfinite native poses')
    if dt!=metadata['dt']:raise ValueError('Same authored physical timestep required')
    # Pinned Newton GeoType values for this authored asset: plane1, sphere3,
    # capsule4, box7. Reject additional shapes rather than omit their ground gap.
    types=source['shape_type'];bodies=source['shape_body'];scale=source['shape_scale'].astype(float)
    local=source['shape_transform'].astype(float);ground=np.flatnonzero((types==1)&(bodies==-1))
    if len(ground)!=1 or not np.array_equal(local[ground[0]],np.array([0,0,0,0,0,0,1])):
        raise ValueError('This audit requires the authored z=0 ground plane')
    rotation=Rotation.from_quat(pose[:,:,3:].reshape(-1,4)).as_matrix().reshape(*pose.shape[:2],3,3)
    gaps=[]
    for shape,body in enumerate(bodies):
        if shape in ground:continue
        if body<0 or types[shape] not in (3,4,7):raise ValueError('Unsupported authored ground-gap shape')
        center=pose[:,body,:3]+np.einsum('kij,j->ki',rotation[:,body],local[shape,:3])
        world=rotation[:,body]@Rotation.from_quat(local[shape,3:]).as_matrix()
        if types[shape]==3:support=np.full(len(points),scale[shape,0])
        elif types[shape]==4:support=scale[shape,0]+np.abs(world[:,2,2])*scale[shape,1]
        else:support=(np.abs(world[:,2])*scale[shape]).sum(-1)
        separation=center[:,2]-support
        gaps.append({'shape':shape,'body':int(body),'initial_surface_ground_separation_m':float(separation[0]),
            'minimum_recorded_surface_ground_separation_m':float(separation.min()),
            'minimum_after_first_step_surface_ground_separation_m':float(separation[1:].min()),
            'maximum_recorded_ground_penetration_m':float(np.maximum(-separation,0).max())})
    particle_gap=points[:,:,2]-source['particle_radius'][None]
    tets=source['tet_indices'];rest=source['particle_q'].astype(float)
    dm=(rest[tets[:,1:]]-rest[tets[:,:1]]).transpose(0,2,1)
    ds=(points[:,tets[:,1:]]-points[:,tets[:,:1]]).transpose(0,1,3,2)
    deformation=ds@np.linalg.inv(dm);det=np.linalg.det(deformation);stretch=np.linalg.svd(deformation,compute_uv=False)
    faces=source['tri_indices'];soft=set(tets.flatten());cloth=faces[[not any(int(i) in soft for i in face) for face in faces]]
    reference=(rest[cloth[:,1:]]-rest[cloth[:,:1]]).transpose(0,2,1)
    gram=reference.transpose(0,2,1)@reference;eigen,vectors=np.linalg.eigh(gram)
    inverse_root=(vectors/np.sqrt(eigen)[:,None,:])@vectors.transpose(0,2,1)
    current=(points[:,cloth[:,1:]]-points[:,cloth[:,:1]]).transpose(0,1,3,2)
    cloth_stretch=np.linalg.svd(current@inverse_root,compute_uv=False)
    crossing_count,pair_count=crossings(points,faces)
    output={'status':'RECORDED_NATIVE_GEOMETRY_AND_DEFORMATION_MEASURED','recording_kind':recording_kind,'physical_substeps':substeps,
        'physical_seconds':seconds,'body_surface_ground_gaps':gaps,
        'particle_radius_surface_ground_gap':{'initial_minimum_m':float(particle_gap[0].min()),
            'all_recorded_minimum_m':float(particle_gap.min()),'after_first_step_minimum_m':float(particle_gap[1:].min()),
            'convention':'Authored particle radius is subtracted from each vertex height; visual triangle surface heights differ by that radius.'},
        'tet_deformation':{'minimum_determinant':float(det.min()),'maximum_determinant':float(det.max()),
            'inverted_recorded_tets':int((det<=0).sum()),'minimum_principal_stretch':float(stretch.min()),'maximum_principal_stretch':float(stretch.max())},
        'cloth_deformation':{'minimum_principal_stretch':float(cloth_stretch.min()),'maximum_principal_stretch':float(cloth_stretch.max()),
            'minimum_area_ratio':float(cloth_stretch.prod(-1).min()),'maximum_area_ratio':float(cloth_stretch.prod(-1).max())},
        'strict_transverse_triangle_crossings':{'checked_nonadjacent_face_pairs':pair_count,
            'recorded_steps_with_crossings':int((crossing_count>0).sum()),'maximum_pairs_crossing_in_one_recorded_state':int(crossing_count.max()),
            'initial_pairs_crossing':int(crossing_count[0])},
        'maximum_particle_finite_difference_speed_m_s':float(np.linalg.norm(np.diff(points,axis=0)/dt,axis=-1).max()),
        'new_optimizer_updates':0,'new_training_admissions':0,'source_recording_authority':str(authority),
        'source_recording_authority_sha256':digest(authority),'source_trajectory_sha256':trajectory_sha,
        'measurement_descriptor_sha256':digest(args.data),
        'script_sha256':digest(Path(__file__)),'quality_accepted':False,
        'unchecked_geometry':['Between-recorded-state continuous motion','Coplanar/edge-only self intersections and surface containment','All deformable/rigid and rigid/rigid pair intersections beyond ground'],
        'scope':'Independent geometry/deformation measurements, with no VBD trajectory matching requirement. Initial penetration is explicit. These sampled, partial geometry checks do not certify nonpenetration, physical plausibility, quality or realtime; native visual and complete pair/path checks remain required.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:output[k] for k in ('status','tet_deformation','cloth_deformation','strict_transverse_triangle_crossings','body_surface_ground_gaps')},indent=2))


if __name__=='__main__':main()
