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


def matched_shell_energy(material, points, reference, frame_dt, pins):
    import sys
    from types import SimpleNamespace

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from wp_vbd.shell_contact_stability import _shell_elastic_energy

    torch.set_num_threads(1)
    scene = SimpleNamespace(**{key: torch.from_numpy(material[key]) for key in (
        'triangles', 'tri_Dm', 'tri_area', 'tri_material', 'bend_edges', 'bend_angle', 'bend_length', 'bend_material')},
        periodic_bending=True)
    scene.bending_indices = torch.where((scene.bend_edges >= 0).all(-1) & (scene.bend_material[:, 0] > 0))[0]
    mass = material['mass'][:points.shape[1]]
    gravity = np.broadcast_to(material['gravity'], material['rest_x'].shape)[:points.shape[1]]

    def elastic_energy(poses, *, patch=None, components=False):
        values = _shell_elastic_energy(scene, torch.from_numpy(poses)[None], patch=patch, components=components)
        if components:
            return np.stack([value[0].numpy() for value in values], -1)
        return values[0].numpy()

    @torch.no_grad()
    def energy(poses):
        period = np.diff(poses, axis=0, prepend=poses[:1]) / frame_dt
        kinetic_by_particle = .5 * np.square(period).sum(-1) * mass
        height_by_particle = -((poses - reference[:1]) * gravity).sum(-1) * mass
        prescribed_mechanical = (kinetic_by_particle[:, pins] + height_by_particle[:, pins]).sum(-1)
        elastic = np.concatenate([elastic_energy(poses[index:index + 16]) for index in range(0, len(poses), 16)])
        increments = np.zeros(len(poses))
        for begin in range(1, len(poses), 16):
            end = min(len(poses), begin + 16)
            before, after = poses[begin - 1:end - 1], poses[begin:end]
            drive_first, drive_last = before.copy(), after.copy()
            drive_first[:, pins], drive_last[:, pins] = after[:, pins], before[:, pins]
            # Attribute energy to the prescribed motion in both orders of
            # changing pins and free material, then average the two values.
            increments[begin:end] = .5 * (elastic_energy(drive_first) - elastic[begin - 1:end - 1]
                                           + elastic[begin:end] - elastic_energy(drive_last))
        return kinetic_by_particle.sum(-1), height_by_particle.sum(-1), elastic, increments.cumsum(), prescribed_mechanical

    native = energy(reference)
    model = energy(points)

    def summarize(terms):
        kinetic, height, elastic, pin_work, prescribed_mechanical = terms
        total = kinetic + height + elastic - native[2][0]
        peak = int(total.argmax())
        remaining = total - prescribed_mechanical - pin_work
        return dict(peak_kinetic_j=float(kinetic.max()), peak_elastic_change_j=float((elastic - native[2][0]).max()),
                    peak_mechanical_relative_initial_reference_j=float(total[peak]), peak_time_s=peak * frame_dt,
                    final_mechanical_relative_initial_reference_j=float(total[-1]),
                    final_elastic_pin_work_j=float(pin_work[-1]),
                    peak_free_mechanical_after_elastic_pin_work_j=float(remaining.max()),
                    final_free_mechanical_after_elastic_pin_work_j=float(remaining[-1]))

    peak_index = int((model[0] + model[1] + model[2]).argmax())
    triangles = material['triangles']
    adjacent = np.unique(triangles[np.isin(triangles, pins).any(-1)])
    pin_ids = torch.as_tensor(pins)
    adjacent_ids = torch.as_tensor(adjacent)

    @torch.no_grad()
    def elastic_regions(poses):
        total = elastic_energy(poses, components=True)
        pinned = elastic_energy(poses, patch=pin_ids, components=True)
        near = elastic_energy(poses, patch=adjacent_ids, components=True)
        return np.stack((pinned, near - pinned, total - near), axis=1)

    regions = elastic_regions(np.stack((reference[0], points[peak_index], reference[peak_index])))
    zones = ('touching_pins', 'touching_pin_neighbors', 'interior')

    def describe(values):
        return {zone: dict(membrane_change_j=float(row[0]), bending_change_j=float(row[1]))
                for zone, row in zip(zones, values - regions[0], strict=True)}

    return dict(model=summarize(model), reference=summarize(native),
                elastic_regions_at_model_energy_peak=dict(time_s=peak_index * frame_dt,
                    model=describe(regions[1]), reference=describe(regions[2]),
                    scope='Element energies relative to the initial reference pose. Triangles and hinges are assigned to the first zone touched by any owner.'),
                scope='Original membrane and bending coefficients, gravity, and 60 Hz interval velocities. '
                      'Elastic pin work averages the changes with free material held at both saved interval endpoints. '
                      'The work-adjusted balance excludes prescribed particles from kinetic and gravitational energy. '
                      'The work estimate omits damping and contact at the pins and the total omits contact energy.')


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
    parser.add_argument('--through-frame', type=int,
                        help='Audit only the committed prefix ending at this frame')
    parser.add_argument('--crossing-stride',type=int,default=60,help='Inspect every Nth saved pose and the terminal pose')
    parser.add_argument('--reconstructed-display', action='store_true',
                        help='Measure the saved original display surface of a reduced-resolution physical rollout')
    parser.add_argument('--test-saved-final',action='store_true',
                        help='Run the pinned Newton authored assertions on the saved terminal state')
    args=parser.parse_args()
    if args.crossing_stride < 1:
        parser.error('A positive crossing stride is required')
    from audit_cloth_twist import crossings
    run=json.loads((args.recording/'recording.json').read_text())
    recorded_frames = run['frames']
    frames = recorded_frames if args.through_frame is None else args.through_frame
    if not 1 <= frames <= recorded_frames:
        parser.error('The audit endpoint must be a committed positive frame index')
    prefix_only = frames < recorded_frames
    display = run.get('original_display_surface') if args.reconstructed_display else None
    if args.reconstructed_display and not display:
        raise ValueError('The recording does not include a timed original-display surface')
    topology_file = 'refined_static.npz' if display else 'static.npz'
    position_file = 'refined_particle_position.npy' if display else 'particle_position.npy'
    with np.load(args.recording/topology_file) as tape:
        rest=tape['rest'].astype(float);faces=tape['faces'];pins=tape['pinned']
    positions = np.load(args.recording/position_file, mmap_mode='r', allow_pickle=False)
    if len(positions) <= frames:
        raise ValueError('The position archive does not cover the committed frames')
    x = np.asarray(positions[:frames+1], dtype=float)
    if display and display['states_geometry_checked'] != recorded_frames + 1:
        raise ValueError('Every saved reconstructed state requires an endpoint geometry check')
    times=np.arange(frames+1)*run['frame_dt']
    with np.load(args.reference) as tape:
        meta=json.loads(str(tape['metadata']))
        if meta['official_demo']!='cloth.example_cloth_twist' or meta['reference_final_check']!='PASS':raise ValueError('Qualified original reference required')
        if not np.array_equal(tape['rest_x'][:2500],rest) or not np.array_equal(tape['triangles'],faces):raise ValueError('Reference/model asset mismatch')
        indices=np.rint(times/meta['dt']).astype(int)
        if indices[-1]>=len(tape['x']):raise ValueError('Reference does not cover model recording')
        reference=tape['x'][indices,:2500].astype(float)
        reference_coefficients = None if display else {key: tape[key] for key in (
            'rest_x', 'mass', 'gravity', 'triangles', 'tri_Dm', 'tri_area', 'tri_material',
            'bend_edges', 'bend_angle', 'bend_length', 'bend_material')}
    if len(rest)!=2500 or x.shape[1:]!=(2500,3) or len(pins)!=100:raise ValueError('Original mesh and both complete prescribed edges required')
    edges=rest[faces[:,1:]]-rest[faces[:,:1]]
    factor=np.linalg.cholesky(edges@edges.swapaxes(-1,-2))
    touches_pins = np.isin(faces, pins).any(axis=1)
    pin_neighbors = np.unique(faces[touches_pins])
    touches_neighbors = np.isin(faces, pin_neighbors).any(axis=1)
    def material(points):
        minimum=float('inf');maximum=0.;area_min=float('inf')
        peak_frame, peak_triangle = 0, 0
        for begin in range(0,len(points),16):
            triangles=points[begin:begin+16,faces]
            deformed=np.linalg.solve(factor[None],triangles[:,:,1:]-triangles[:,:,:1])
            metric=deformed@deformed.swapaxes(-1,-2)
            stretch=np.sqrt(np.linalg.eigvalsh(metric).clip(0))
            minimum = min(minimum, float(stretch.min()))
            largest = stretch[..., -1]
            local_frame, triangle = np.unravel_index(largest.argmax(), largest.shape)
            if largest[local_frame, triangle] > maximum:
                maximum = float(largest[local_frame, triangle])
                peak_frame, peak_triangle = int(begin + local_frame), int(triangle)
            area_min=min(area_min,float(np.sqrt(np.linalg.det(metric).clip(0)).min()))
        if touches_pins[peak_triangle]:
            region = 'touching_pins'
        elif touches_neighbors[peak_triangle]:
            region = 'touching_pin_neighbors'
        else:
            region = 'interior'
        return dict(minimum_principal_stretch=minimum, maximum_principal_stretch=maximum,
                    minimum_triangle_area_ratio=area_min, maximum_stretch_frame=peak_frame,
                    maximum_stretch_triangle=peak_triangle, maximum_stretch_region=region)
    own=material(x);native=material(reference)
    own_motion=motion_and_folds(x,faces,run['frame_dt'])
    native_motion=motion_and_folds(reference,faces,run['frame_dt'])
    pin_error=float(np.linalg.norm(x[:,pins]-reference[:,pins],axis=-1).max())
    radius=float(np.linalg.norm(rest[pins][:,[0,2]],axis=-1).max())
    # Original source drives the BEGINNING of each solver step. Numerical
    # step-count changes shift frame-end pin phases by O(h_model-h_native).
    schedule=run.get('time_step_schedule') or [
        {'first_frame':0,'physical_dt':run['physical_dt'],'substeps_per_frame':run['physical_substeps_per_frame']}]
    end_steps = []
    for row in schedule:
        intervals = row.get('physical_intervals_s')
        if intervals is None:
            step = row['physical_dt']
        else:
            if (len(intervals) != row['substeps_per_frame'] or not intervals
                    or not np.isfinite(intervals).all() or min(intervals) <= 0.
                    or not np.isclose(sum(intervals), run['frame_dt'], rtol=0., atol=1e-12)):
                raise ValueError('Recorded physical intervals must cover exactly one display frame')
            step = intervals[-1]
        end_steps.append(step)
    phase_offset = max(abs(step - meta['dt']) for step in end_steps)
    pin_tolerance=radius*abs(run['rotation_angular_velocity_rad_s'])*phase_offset+.0005
    samples=[]
    for index in sorted(set([*range(0,len(times),args.crossing_stride),len(times)-1])):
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
    authored={'status':'NOT_RUN' if prefix_only else run.get('authored_final_check','NOT_RUN'),
              'executed_on_saved_state':False}
    if args.test_saved_final and not prefix_only and run['status']=='MODEL_RECORDING_COMPLETE':
        velocity_file = 'refined_final_particle_velocity.npy' if display else 'final_particle_velocity.npy'
        velocity=np.load(args.recording/velocity_file,allow_pickle=False)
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
    if prefix_only:
        calls = None
    adaptive=run.get('adaptive_substeps')
    if adaptive and not prefix_only:
        if nominal_calls!=run['physical_substeps'] or not np.isclose(run['accepted_physical_seconds'],times[-1],atol=1e-8):
            reasons.append('accepted adaptive steps do not cover the saved frame timeline')
        if calls is None or calls<nominal_calls:
            reasons.append('missing physical or neural work in the adaptive schedule')
    result=dict(status='PASS' if not reasons else 'FAIL',reasons=reasons,physical_seconds=float(times[-1]),
        frames_audited=frames, committed_recording_frames=recorded_frames, checkpoint_sha256=run.get('checkpoint_sha256'),
        original_cloth_particles=2500,prescribed_particles=100,model_material=own,reference_material=native,
        maximum_pin_difference_m=pin_error,controller_phase_allowance_m=pin_tolerance,
        nominal_network_calls=nominal_calls,actual_network_calls=calls,
        authored_final_check=authored,
        full_trajectory_shape_rms_m=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))),phase_shape_rms=phase,
        maximum_sampled_self_crossing_depth_m=maximum,crossing_stride=args.crossing_stride,samples=samples,
        visual_reproduction_certified=False,
        model_motion_and_folds=own_motion,reference_motion_and_folds=native_motion,
        scope='Saved original-asset states only. Physical checks and sampled crossings; not a continuous intersection certificate or a substitute for visual reproduction review. No geometry correction/interpolation.')
    if reference_coefficients is not None and np.isfinite(x).all():
        result['matched_shell_energy'] = matched_shell_energy(reference_coefficients, x, reference, run['frame_dt'], pins)
    if display:
        result.update(physical_particle_count=run['particle_count'], checked_display_surface=display,
                      scope='Original display mesh reconstructed from the reduced physical mesh. '
                            'Material and sampled crossing metrics refer to this reconstructed surface.')
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','model_motion_and_folds','reference_motion_and_folds')},indent=2))
    if reasons:raise SystemExit(1)


if __name__=='__main__':main()
