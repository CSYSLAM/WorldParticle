"""Separate measured gripper-relative creep from lift and material deformation.

No dynamics or optimization. The final reported Coulomb ratio is a diagnostic
for saved contact rows, not a feasible six-dimensional grasp wrench bound.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def substep_quality(recording, run):
    path = recording / 'inertial_substeps.json'
    if not path.exists():
        return None
    rows = json.loads(path.read_text())
    if (len(rows) != run['adaptive_requested_intervals'] or not rows
            or sum(row['accepted_physical_substeps'] for row in rows) != run['adaptive_accepted_substeps']):
        raise ValueError(f'Incomplete requested-interval trace: {path}')
    field = 'minimum_tet_volume_ratio'
    if not all(math.isfinite(row[field]) for row in rows):
        raise ValueError(f'Nonfinite tetrahedron volume in {path}')
    phases = dict.fromkeys(row['phase'] for row in rows)
    return {
        'all_accepted_substeps_sampled': all(row['accepted_physical_substeps'] == 1 for row in rows),
        'requested_interval_endpoints': len(rows),
        'route_counts': dict(Counter(row['route'] for row in rows)),
        'minimum_volume_endpoint': min(rows, key=lambda row: row[field]),
        'minimum_volume_by_phase': {phase: min(row[field] for row in rows if row['phase'] == phase)
                                    for phase in phases},
    }


def penetration(run, example, positions, poses, command_times, hold_end, wp, newton):
    """Measure overlaps on native witnesses at each saved physical state."""
    import numpy as np
    import torch
    from wp_vbd.soft_surface_ports import native_state
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.surface_joint_scene import export_model

    model = example.model
    scene = export_model(model, run['solver_configuration'], run['scene'], newton, run['physical_dt'], 'cpu')
    scene.metadata['detection_motion_budget'] = run.get('detection_motion_budget') or .012
    oracle = SurfaceJointCollisionOracle(model, scene, wp, newton)
    maximum_overlap = {'robot': 0., 'world': 0.}
    overlap_witness = {'robot': None, 'world': None}
    first_overlap = {'robot': None, 'world': None}
    first_robot_positive_depth_s = None
    fingers = [model.particle_count + i for i, label in enumerate(model.body_label)
               if label.rsplit('/', 1)[-1] in ('fr3_leftfinger', 'fr3_rightfinger')]
    lift_loads, hold_loads = [], []
    with torch.no_grad():
        for x, body, time in zip(positions, poses, command_times):
            example.state_0.particle_q.assign(x.astype(np.float32))
            example.state_0.body_q.assign(body.astype(np.float32))
            state, com, _ = native_state(model, example.state_0, wp)
            snapshot = oracle.query(state)
            contacts = snapshot.soft
            depth = contacts.geometry(state, com, jacobian=False)[-1][0]
            overlap = (depth - contacts.shape_margin).clamp_min(0.)
            owner = contacts.ports.owners[:, 0]
            eligible = (contacts.mesh_force_filter(state, com)[0] if contacts.mesh_force_filter is not None
                        else torch.ones_like(overlap, dtype=torch.bool))
            robot_mask = eligible & (owner >= model.particle_count) & (owner < scene.world)
            world_mask = eligible & (owner == scene.world)
            if first_robot_positive_depth_s is None and bool((robot_mask & (depth > 0.)).any()):
                first_robot_positive_depth_s = float(time)
            for label, mask in (('robot', robot_mask), ('world', world_mask)):
                rows = torch.where(mask)[0]
                if not len(rows):
                    continue
                index = rows[overlap[rows].argmax()]
                peak = float(overlap[index])
                if peak > maximum_overlap[label]:
                    maximum_overlap[label] = peak
                    body = ('world' if label == 'world' else str(model.body_label[int(owner[index]) - model.particle_count]))
                    witness = {'time_s': float(time), 'body': body}
                    overlap_witness[label] = witness
                    if first_overlap[label] is None:
                        first_overlap[label] = {**witness, 'overlap_m': peak}
            if len(fingers) == 2 and 2.1 - 1e-9 <= time <= hold_end + 1e-9:
                stiffness = snapshot.soft_material.stiffness
                witnesses = [eligible & (owner == finger) & (stiffness > 0.) for finger in fingers]
                elastic = depth.clamp_min(0.) * stiffness
                vertical_tangent = (1. - contacts.normal[:, 2].square()).clamp_min(0.).sqrt()
                capacity = elastic * snapshot.soft_material.friction * vertical_tangent
                phase_loads = lift_loads if time < 3.3 - 1e-9 else hold_loads
                phase_loads.append(dict(time_s=float(time),
                    contact_rows=[int(((depth > 0.) & rows).sum()) for rows in witnesses],
                    physical_overlap_rows=[int(((overlap > 0.) & rows).sum()) for rows in witnesses],
                    nearest_witness_gap_m=[-float(depth[rows].max()) if bool(rows.any()) else None
                                           for rows in witnesses],
                    elastic_load_proxy_n=[float(elastic[rows].sum()) for rows in witnesses],
                    vertical_friction_capacity_proxy_n=[float(capacity[rows].sum()) for rows in witnesses]))
    bilateral = sum(all(row['contact_rows']) for row in hold_loads)
    return {'sampled_states': len(positions), 'maximum_robot_material_overlap_m': maximum_overlap['robot'],
            'maximum_world_material_overlap_m': maximum_overlap['world'],
            'maximum_robot_material_overlap_witness': overlap_witness['robot'],
            'maximum_world_material_overlap_witness': overlap_witness['world'],
            'first_robot_material_overlap': first_overlap['robot'],
            'first_world_material_overlap': first_overlap['world'],
            'first_robot_positive_contact_depth_s': first_robot_positive_depth_s,
            'hold_states_checked_for_two_jaws': len(hold_loads),
            'hold_states_with_two_loaded_jaws': bilateral, 'hold_jaw_witnesses': hold_loads,
            'lift_jaw_witnesses': lift_loads,
            'jaw_load_proxy_scope': 'Elastic load from saved witnesses and solver margin. Vertical capacity projects its Coulomb bound onto gravity. No damping or actual tangent force is included.'}


def hold_acceptance(case):
    contact = case['sampled_penetration']
    hold = case['whole_object_lift_during_commanded_hold']
    checks = {
        'completed_rollout': case['integration_completed'],
        'lift_above_2cm': case['object_lift_above_2cm_observed'],
        'entire_object_above_5mm_during_hold': bool(hold and hold['all_saved_hold_states_clear_by_5mm']),
        'bilateral_jaw_loading_throughout_hold': bool(contact and contact['hold_states_checked_for_two_jaws']
            and contact['hold_states_with_two_loaded_jaws'] == contact['hold_states_checked_for_two_jaws']),
        'positive_tetrahedron_volume': case['minimum_tet_volume_ratio'] > 0,
        'finite_particle_velocity': case['particle_velocity_finite'],
    }
    return {'status': 'PASS' if all(checks.values()) else 'FAIL', 'checks': checks}


def compare_hold(candidate, baseline):
    parameters = candidate['physical_parameters']
    other = baseline['physical_parameters']
    mismatches = [key for key, value in parameters.items() if value != other.get(key)]
    if mismatches:
        return {'status': 'DIFFERENT_PHYSICAL_INPUTS', 'mismatched_parameters': mismatches}
    changes = {key: candidate[key] - baseline[key] for key in
               ('peak_com_lift_m', 'peak_nonrigid_mass_rms_m', 'minimum_tet_volume_ratio', 'maximum_tet_volume_ratio')}
    left, right = (case['whole_object_lift_during_commanded_hold'] for case in (candidate, baseline))
    if left and right:
        key = 'minimum_table_clearance_during_hold_m'
        changes[key] = left[key] - right[key]
    left, right = (case['sampled_penetration'] for case in (candidate, baseline))
    if left and right:
        for key in ('maximum_robot_material_overlap_m', 'maximum_world_material_overlap_m'):
            changes[key] = left[key] - right[key]
    reference_phases = {row['phase']: row for row in baseline['slip_intervals']}
    for row in candidate['slip_intervals']:
        phase = row['phase']
        if phase in reference_phases:
            key = 'maximum_com_excursion_relative_to_hand_m'
            changes[f'{phase}_{key}'] = row[key] - reference_phases[phase][key]
    left, right = (case.get('material_energy', {}) for case in (candidate, baseline))
    for key in ('peak_kinetic_j', 'peak_elastic_change_j', 'peak_mechanical_relative_potential_j'):
        if key in left and key in right:
            changes[key] = left[key] - right[key]
    return {'status': 'MATCHED_PHYSICAL_INPUTS', 'candidate_minus_baseline': changes}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings',nargs='+',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--include-native-reference',action='store_true',
                        help='Also audit explicitly recorded offline VBD references')
    parser.add_argument('--check-geometry',action='store_true',
                        help='Measure contact penetration on every saved state using native collision witnesses')
    parser.add_argument('--qualify-hold', action='store_true', help='Require a complete bilateral hold with the whole object lifted')
    args=parser.parse_args()
    if args.qualify_hold and not args.check_geometry:
        parser.error('Hold acceptance requires --check-geometry')
    import numpy as np
    from scipy.spatial.transform import Rotation
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.franka_vbd_scene import build
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init();wp.set_device('cpu')
    def forbidden(*unused,**options):raise AssertionError('Saved-state audit must not execute dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbidden;cls.step=forbidden
    cases=[]
    for recording in args.recordings:
        run=json.loads((recording/'run.json').read_text())
        reference=run['mode']=='offline_vbd_reference'
        allowed_mode=run['mode']=='shared_network_inference' or (reference and args.include_native_reference)
        if run['scene']!='research.franka_vbd_block' or not allowed_mode:
            raise ValueError('An independently recorded Franka/soft-block model rollout is required')
        if run['newton_source']['revision']!=newton_revision():raise ValueError('Use the recorded Newton source')
        if run['teacher_trajectory_reads'] or any(run['forbidden_solver_calls'].values()):
            raise ValueError('Unexpected teacher reads or solver calls in the recording')
        p=run['physical_parameters'];e=build(wp,newton,device='cpu',initialize_controls=False,
            material_mu=p['tet_material'][0],material_lambda=p['tet_material'][1],
            arm_drive_ke=p['arm_drive_ke'],friction=p.get('friction_override'),block_size=p.get('block_size_m'))
        # The pinned URDF parser merges the fixed hand into fr3_link7.
        # Use that actual rigid pose, never the commanded tool coordinates.
        names=list(e.model.body_label)
        hand_ids=[i for i,name in enumerate(names) if name.endswith('/fr3_hand') or name.endswith('fr3_hand')]
        if not hand_ids:hand_ids=[i for i,name in enumerate(names) if name.endswith('/fr3_link7')]
        if len(hand_ids)!=1:raise ValueError('Unique physical fr3_hand body required: '+repr(names))
        hand_id=hand_ids[0]
        mass=e.model.particle_mass.numpy().astype(np.float64);weight=mass.sum()*9.81
        with np.load(recording/'trajectory.npz') as archive:
            x=archive['particle_position'].astype(np.float64);poses=archive['body_pose'].astype(np.float64)
            times=archive['physical_time'].astype(np.float64);rest=archive['particle_rest'].astype(np.float64)
            tets=archive['tets'];vel=archive['particle_velocity'].astype(np.float64)
            phases=archive['phase'] if 'phase' in archive else None
        center=(x*mass[None,:,None]).sum(1)/mass.sum()
        from wp_vbd.franka_lift_metrics import table_height,whole_object_lift
        lift=whole_object_lift(x,times,table_height(e.model,newton))
        hand=poses[:,hand_id];rotation=Rotation.from_quat(hand[:,3:])
        relative=rotation.inv().apply(center-hand[:,:3])
        rows=[]
        global_times=times+run.get('initial_command_time',0.)
        release=run.get('teacher_release')
        hold_end=min(4.,release['start_time_s']) if release else 4.
        hold_mask=(global_times>=3.3-1e-9)&(global_times<=hold_end+1e-9)
        hold_coverage=bool(global_times[0]<=3.3+1e-9 and global_times[-1]>=hold_end-1e-9 and hold_mask.sum()>=2)
        hold_lift=whole_object_lift(x[hold_mask],times[hold_mask],table_height(e.model,newton)) if hold_coverage else None
        if hold_lift is not None:
            hold_lift['minimum_table_clearance_during_hold_m']=float(x[hold_mask,:,2].min()-table_height(e.model,newton))
            hold_lift['all_saved_hold_states_clear_by_5mm']=bool((x[hold_mask,:,2].min(1)-table_height(e.model,newton)>.005).all())
        release_result=None
        if release and global_times[-1]>=release['start_time_s']-1e-9:
            opening=int(np.abs(global_times-release['start_time_s']).argmin())
            release_result={'command_time_s':release['start_time_s'],
                'COM_drop_until_end_m':float(center[opening,2]-center[-1,2]),
                'final_lowest_vertex_table_clearance_m':float(x[-1,:,2].min()-table_height(e.model,newton)),
                'final_active_robot_material_rows':run.get('last_diagnostic',{}).get('active_dynamic_particle_body_rows')}
        intervals=[('lift',2.1,3.3),('hold',3.3,hold_end)]
        if release:
            intervals.append(('opening_and_release',release['start_time_s'],
                min(float(global_times[-1]),release['start_time_s']+release['duration_s']+.35)))
        for phase,first,last in intervals:
            if last<=first:continue
            a,b=(int(np.abs(global_times-value).argmin()) for value in (first,last))
            if abs(global_times[a]-first)>run['frame_dt']*.51 or abs(global_times[b]-last)>run['frame_dt']*.51:
                continue
            gravity_in_hand=rotation[a].inv().apply([0.,0.,-1.])
            excursion = relative[a:b + 1] - relative[a]
            creep=float(excursion[-1]@gravity_in_hand)
            excursion_size = np.linalg.norm(excursion, axis=-1)
            peak = int(excursion_size.argmax())
            rows.append({'phase':phase,'start_s':float(global_times[a]),'end_s':float(global_times[b]),
                         'downward_com_motion_relative_to_hand_m':creep,
                         'maximum_com_excursion_relative_to_hand_m':float(excursion_size[peak]),
                         'maximum_com_excursion_time_s':float(global_times[a + peak]),
                         'com_excursion_at_peak_in_hand_m':excursion[peak].tolist(),
                         'mean_relative_creep_m_s':creep/(times[b]-times[a]),
                         'world_com_vertical_change_m':float(center[b,2]-center[a,2])})
        origin=rest-(rest*mass[:,None]).sum(0)/mass.sum();rms=[];orientation=[]
        for points in x:
            centered=points-(points*mass[:,None]).sum(0)/mass.sum()
            u,_,vt=np.linalg.svd((origin*mass[:,None]).T@centered)
            frame=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
            orientation.append(float(np.degrees(np.arccos(np.clip((np.trace(frame)-1)*.5,-1.,1.)))))
            displacement=centered-origin@frame
            rms.append(float(np.sqrt(((displacement**2).sum(-1)*mass).sum()/mass.sum())))
        shape=x[:,tets];rest_shape=rest[tets]
        volume=np.linalg.det((shape[:,:,1:]-shape[:,:,:1])@np.linalg.inv(rest_shape[:,1:]-rest_shape[:,:1]))
        from tet_energy_review import sample as sample_energy, peaks as energy_peaks
        material_energy, energy_times = sample_energy(e.model, x, vel, global_times)
        phase_quality={}
        if phases is not None:
            if len(phases)==len(x)-1:
                # Inference stores one phase per transition and includes
                # the initial condition as its first saved state.
                phases=np.concatenate((['initial'],phases))
            for phase in dict.fromkeys(phases.tolist()):
                ids=np.flatnonzero(phases==phase)
                phase_volume = volume[ids]
                minimum, minimum_tet = np.unravel_index(phase_volume.argmin(), phase_volume.shape)
                maximum, maximum_tet = np.unravel_index(phase_volume.argmax(), phase_volume.shape)
                phase_quality[str(phase)]={
                    'lowest_volume_ratio':float(phase_volume[minimum, minimum_tet]),
                    'lowest_volume_time_s':float(global_times[ids[minimum]]),
                    'lowest_volume_tet':int(minimum_tet),
                    'highest_volume_ratio':float(phase_volume[maximum, maximum_tet]),
                    'highest_volume_time_s':float(global_times[ids[maximum]]),
                    'highest_volume_tet':int(maximum_tet),
                    'peak_rotation_from_rest_deg':max(orientation[i] for i in ids),
                    'peak_nonrigid_mass_rms_m':max(rms[i] for i in ids),
                    'material_energy':energy_peaks(material_energy[ids], energy_times[ids])}
        diagnostic=run.get('last_diagnostic',{})
        contact_geometry = penetration(run,e,x,poses,global_times,hold_end,wp,newton) if args.check_geometry else None
        ground_support_prefix = None
        if contact_geometry is not None:
            first_contact = contact_geometry['first_robot_positive_contact_depth_s']
            prefix = np.flatnonzero(global_times < first_contact) if first_contact is not None else np.arange(len(x))
            if len(prefix):
                ground_support_prefix = dict(last_time_s=float(global_times[prefix[-1]]), saved_states=len(prefix),
                    minimum_tet_volume_ratio=float(volume[prefix].min()), maximum_tet_volume_ratio=float(volume[prefix].max()),
                    material_energy=energy_peaks(material_energy[prefix], energy_times[prefix]))
        cases.append({'recording':str(recording.resolve()),'hand_body_id':hand_id,
            'recording_mode':run['mode'],'block_size_m':p.get('block_size_m'),
            'physical_parameters':p,
            'integration_completed':run['status']=='COMPLETE',
            'peak_com_lift_m':float(center[:,2].max()-center[0,2]),
            'peak_hand_body_lift_m':float(hand[:,2].max()-hand[0,2]),
            'object_lift_above_2cm_observed':bool(center[:,2].max()-center[0,2]>.02),
            'whole_object_lift':lift,
            'whole_object_lift_during_commanded_hold':hold_lift,
            'release_result':release_result,
            'physical_dt_s':run['physical_dt'],'material_mass_kg':float(mass.sum()),'weight_N':float(weight),
            'friction_coefficient':p['soft_contact_mu'],'slip_intervals':rows,
            'peak_nonrigid_mass_rms_m':max(rms),'minimum_tet_volume_ratio':float(volume.min()),
            'maximum_tet_volume_ratio':float(volume.max()),
            'deformation_by_phase':phase_quality,
            'material_energy':energy_peaks(material_energy, energy_times),
            'requested_interval_deformation':substep_quality(recording,run),
            'sampled_penetration':contact_geometry,
            'before_first_sampled_robot_contact':ground_support_prefix,
            'final_coulomb_row_max_utilization':diagnostic.get('maximum_dynamic_soft_coulomb_ratio'),
            'final_reported_dynamic_normal_load_N':diagnostic.get('dynamic_soft_normal_load_sum'),
            'final_reported_dynamic_tangent_force_world_N':diagnostic.get('dynamic_soft_tangent_force_world'),
            'final_reported_dynamic_coulomb_capacity_N':diagnostic.get('dynamic_soft_coulomb_capacity_sum'),
            'force_diagnostic_scope':'Final saved contact rows only. Capacity sums are not a feasible grasp wrench or force-balance proof.',
            'particle_velocity_finite':bool(np.isfinite(vel).all())})
    result={'cases':cases,'native_dynamics_calls':0,'optimizer_updates':0,
        'scope':'Measured COM motion in actual hand coordinates includes sliding and deformation; local contact tracking is needed to separate them exactly. Opening/release motion is intentional and excluded from the hold interval.',
        'energy_scope':'Saved deformable body only. Gravitational and elastic potentials are relative to the first saved pose. Robot work, stored contact energy and numerical stabilization are outside these measurements.'}
    if args.qualify_hold:
        for case in cases:
            case['hold_acceptance'] = hold_acceptance(case)
        result['status'] = cases[0]['hold_acceptance']['status']
        if len(cases) == 2:
            result['baseline_comparison'] = compare_hold(*cases)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
    if args.qualify_hold and result['status'] != 'PASS':
        raise SystemExit(1)


if __name__=='__main__':main()
