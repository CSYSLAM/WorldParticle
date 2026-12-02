"""Offline original-asset, timeline, material and sampled self-crossing checks."""
import argparse
import json
from pathlib import Path

import numpy as np


def motion_and_folds(points,faces,frame_dt):
    """Descriptive diagnostics on the same display-time grid, not pass thresholds."""
    adjacent={};pairs=[]
    for triangle,face in enumerate(faces):
        for i,j in ((0,1),(1,2),(2,0)):
            edge=tuple(sorted((int(face[i]),int(face[j]))))
            if edge in adjacent:pairs.append((adjacent.pop(edge),triangle))
            else:adjacent[edge]=triangle
    pairs=np.asarray(pairs,dtype=int).reshape(-1,2)
    mean_angles=[];tail_angles=[]
    for begin in range(0,len(points),16):
        triangles=points[begin:begin+16,faces]
        normals=np.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0])
        normals/=np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-20)
        a=normals[:,pairs[:,0]];b=normals[:,pairs[:,1]]
        angles=np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1))
        mean_angles.extend(angles.mean(axis=-1).tolist())
        tail_angles.extend(np.quantile(angles,.95,axis=-1).tolist())
    velocity=np.diff(points,axis=0)/frame_dt
    acceleration=np.diff(velocity,axis=0)/frame_dt
    return dict(mean_absolute_dihedral_rad=mean_angles,per_frame_p95_absolute_dihedral_rad=tail_angles,
        maximum_display_interval_particle_speed_m_s=float(np.linalg.norm(velocity,axis=-1).max()) if len(velocity) else None,
        p99_display_interval_particle_acceleration_m_s2=float(np.quantile(np.linalg.norm(acceleration,axis=-1),.99)) if len(acceleration) else None,
        scope='Same 60-Hz saved states; finite differences are interval observations, not native instantaneous velocities. Fold values are descriptive, not acceptance thresholds.')


def test_saved_terminal_state(recording, final_position, final_velocity, run):
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from wp_vbd.newton_source import activate_newton_source, newton_revision
    activate_newton_source()
    if run['newton_source']['revision'] != newton_revision():
        raise ValueError(f'Use the recorded Newton revision for the authored terminal test in {recording}')
    import newton
    import warp as wp
    from newton.examples.cloth.example_cloth_twist import Example

    state = newton.State()
    state.particle_q = wp.array(final_position.astype(np.float32), dtype=wp.vec3, device='cpu')
    state.particle_qd = wp.array(final_velocity.astype(np.float32), dtype=wp.vec3, device='cpu')
    try:
        Example.test_final(SimpleNamespace(state_0=state))
    except (ValueError, AssertionError) as error:
        return {'status': 'FAIL', 'executed_on_saved_state': True, 'failure': str(error)}
    return {'status': 'PASS', 'executed_on_saved_state': True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--recording',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--test-saved-final',action='store_true',
                        help='Run the pinned Newton authored assertions on the saved terminal state')
    args=parser.parse_args()
    from audit_cloth_twist import crossings
    run=json.loads((args.recording/'recording.json').read_text())
    with np.load(args.recording/'static.npz') as tape:
        rest=tape['rest'].astype(float);faces=tape['faces'];pins=tape['pinned']
    frames=run['frames'];x=np.asarray(np.load(args.recording/'particle_position.npy',mmap_mode='r')[:frames+1],dtype=float)
    times=np.arange(frames+1)*run['frame_dt']
    with np.load(args.reference) as tape:
        meta=json.loads(str(tape['metadata']))
        if meta['official_demo']!='cloth.example_cloth_twist' or meta['reference_final_check']!='PASS':raise ValueError('Qualified original reference required')
        if not np.array_equal(tape['rest_x'][:2500],rest) or not np.array_equal(tape['triangles'],faces):raise ValueError('Reference/model asset mismatch')
        indices=np.rint(times/meta['dt']).astype(int)
        if indices[-1]>=len(tape['x']):raise ValueError('Reference does not cover model recording')
        reference=tape['x'][indices,:2500].astype(float)
    if len(rest)!=2500 or x.shape[1:]!=(2500,3) or len(pins)!=100:raise ValueError('Original mesh and both complete prescribed edges required')
    edges=rest[faces[:,1:]]-rest[faces[:,:1]]
    factor=np.linalg.cholesky(edges@edges.swapaxes(-1,-2))
    def material(points):
        minimum=float('inf');maximum=0.;area_min=float('inf')
        for begin in range(0,len(points),16):
            triangles=points[begin:begin+16,faces]
            deformed=np.linalg.solve(factor[None],triangles[:,:,1:]-triangles[:,:,:1])
            metric=deformed@deformed.swapaxes(-1,-2)
            stretch=np.sqrt(np.linalg.eigvalsh(metric).clip(0))
            minimum=min(minimum,float(stretch.min()));maximum=max(maximum,float(stretch.max()))
            area_min=min(area_min,float(np.sqrt(np.linalg.det(metric).clip(0)).min()))
        return dict(minimum_principal_stretch=minimum,maximum_principal_stretch=maximum,minimum_triangle_area_ratio=area_min)
    own=material(x);native=material(reference)
    own_motion=motion_and_folds(x,faces,run['frame_dt'])
    native_motion=motion_and_folds(reference,faces,run['frame_dt'])
    pin_error=float(np.linalg.norm(x[:,pins]-reference[:,pins],axis=-1).max())
    radius=float(np.linalg.norm(rest[pins][:,[0,2]],axis=-1).max())
    # Original source drives the BEGINNING of each solver step. Numerical
    # step-count changes shift frame-end pin phases by O(h_model-h_native).
    schedule=run.get('time_step_schedule') or [
        {'first_frame':0,'physical_dt':run['physical_dt'],'substeps_per_frame':run['physical_substeps_per_frame']}]
    phase_offset=max(abs(row['physical_dt']-meta['dt']) for row in schedule)
    pin_tolerance=radius*abs(run['rotation_angular_velocity_rad_s'])*phase_offset+.0005
    samples=[]
    for index in sorted(set([*range(0,len(times),60),len(times)-1])):
        count,depth=crossings(x[index],faces)
        reference_count,reference_depth=crossings(reference[index],faces)
        samples.append(dict(time=float(times[index]),model_crossings=count,model_depth_m=depth,
            reference_crossings=reference_count,reference_depth_m=reference_depth))
    reasons=[]
    if run['status']!='MODEL_RECORDING_COMPLETE' or times[-1]<11-1e-8:reasons.append('incomplete original 10-second rotation and 1-second hold')
    if run.get('preview_asset') is not None:reasons.append('asset was simplified')
    if not np.isfinite(x).all():reasons.append('nonfinite model state')
    if any(run['full_vbd_prediction_calls'].values()) or run['teacher_trajectory_reads']:reasons.append('native dynamics or teacher input used by model')
    if not run.get('all_model_tensor_values_unchanged',False):reasons.append('model parameter immutability not certified')
    authored={'status':run.get('authored_final_check','NOT_RUN'),'executed_on_saved_state':False}
    if args.test_saved_final and run['status']=='MODEL_RECORDING_COMPLETE':
        velocity=np.load(args.recording/'final_particle_velocity.npy',allow_pickle=False)
        if velocity.shape!=x[-1].shape:
            raise ValueError('Saved terminal velocities do not match the authored material mesh')
        authored=test_saved_terminal_state(args.recording,x[-1],velocity,run)
    if authored['status']!='PASS':reasons.append('original authored final assertions not passed')
    if pin_error>pin_tolerance:reasons.append('prescribed edges differ beyond the numerical controller phase allowance')
    if own['maximum_principal_stretch']>max(1.6,1.25*native['maximum_principal_stretch']):reasons.append('large stretch relative to original reference')
    if own['minimum_triangle_area_ratio']<max(.25,.5*native['minimum_triangle_area_ratio']):reasons.append('large triangle collapse relative to original reference')
    maximum=max(s['model_depth_m'] for s in samples)
    if maximum>max(.003,max(s['reference_depth_m'] for s in samples)+.001):reasons.append('large sampled self-crossing')
    delta=x-reference;phase=[]
    for lo,hi in [(0,2),(2,4),(4,6),(6,8),(8,10),(10,11)]:
        mask=(times>=lo)&(times<=hi)
        if mask.any():phase.append(dict(seconds=[lo,hi],shape_rms_m=float(np.sqrt(np.mean(np.sum(delta[mask]**2,axis=-1))))))
    calls=run.get('full_timeline_neural_calls',run['neural_response']['calls'])
    if 'full_timeline_neural_calls' not in run and run.get('resume_search_equivalence',{}).get(
            'positions_velocities_history_and_clock_bitwise_equal'):
        source=Path(run['resume']['source_recording'])/'recording.json'
        parent=json.loads(source.read_text())
        if parent['neural_response']['calls']==parent['physical_substeps']:
            calls+=run['resume']['starting_frame']*run['physical_substeps_per_frame']
    nominal_calls=sum((min(frames,schedule[i+1]['first_frame'] if i+1<len(schedule) else frames)
                       -row['first_frame'])*row['substeps_per_frame']
                      for i,row in enumerate(schedule) if row['first_frame']<frames)
    adaptive=run.get('adaptive_substeps')
    if adaptive:
        if nominal_calls!=run['physical_substeps'] or not np.isclose(run['accepted_physical_seconds'],times[-1],atol=1e-8):
            reasons.append('accepted adaptive steps do not cover the saved frame timeline')
        if calls is None or calls<nominal_calls:
            reasons.append('missing physical or neural work in the adaptive schedule')
    result=dict(status='PASS' if not reasons else 'FAIL',reasons=reasons,physical_seconds=float(times[-1]),
        original_cloth_particles=2500,prescribed_particles=100,model_material=own,reference_material=native,
        maximum_pin_difference_m=pin_error,controller_phase_allowance_m=pin_tolerance,
        nominal_network_calls=nominal_calls,actual_network_calls=calls,
        authored_final_check=authored,
        full_trajectory_shape_rms_m=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))),phase_shape_rms=phase,
        maximum_sampled_self_crossing_depth_m=maximum,samples=samples,visual_reproduction_certified=False,
        model_motion_and_folds=own_motion,reference_motion_and_folds=native_motion,
        scope='Saved original-asset states only. Physical checks and sampled crossings; not a continuous intersection certificate or a substitute for visual reproduction review. No geometry correction/interpolation.')
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','model_motion_and_folds','reference_motion_and_folds')},indent=2))
    if reasons:raise SystemExit(1)


if __name__=='__main__':main()
