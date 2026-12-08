"""Audit saved Piper task, deformation and native geometry without dynamics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    reference = p.add_mutually_exclusive_group()
    reference.add_argument('--native-recovery', action='store_true',
                           help='Audit an offline VBD continuation from a model state')
    reference.add_argument('--native-supported-recovery', action='store_true',
                           help='Audit only the independent continuation of an already supported stack')
    reference.add_argument('--native-reference', action='store_true',
                           help='Audit an offline VBD reference from the authored initial state')
    reference.add_argument('--allow-analytic-ablation', action='store_true',
                           help='Audit a matched residual rollout with zero shared-network calls')
    p.add_argument('--grasp-window', action='append', nargs=2, type=float, default=[], metavar=('START', 'END'),
                   help='Also check loaded-grasp evidence in a specified pre-placement time window')
    a=p.parse_args()
    run=json.loads((a.recording/'run.json').read_text())
    recovery = a.native_recovery or a.native_supported_recovery
    native = recovery or a.native_reference
    if a.grasp_window and (not a.native_recovery or any(not 0. <= first < last <= 3.4
                                                      for first, last in a.grasp_window)):
        p.error('Grasp windows require an independent native recovery before 3.4 s')
    mode = ('continuous_pure_vbd_continuation' if recovery else
            'continuous_pure_vbd_teacher' if a.native_reference else
            'analytic_residual_ablation' if a.allow_analytic_ablation else 'shared_network_inference')
    if (run['scene'] != 'research.piper_soft_place' or run['mode'] != mode
            or any(run.get('forbidden_solver_calls', {}).values()) or run['teacher_trajectory_reads']):
        raise ValueError(f'A Piper recording in {mode} mode is required')
    if a.allow_analytic_ablation and run['nn_backbone_calls'] != 0:
        raise ValueError('The analytic control must have zero shared-network calls')
    if native and (bool(run['source_start_frame']) != recovery
                   or not run['endpoint_audit']['valid'] or run['nn_backbone_calls']
                   or not run['native_dynamics_calls'] or run['native_dynamics_calls'] != run['physical_substeps']):
        raise ValueError('An independently integrated and physically valid VBD tape is required')
    if native:
        start = run['source_start_time_s']
        if a.native_supported_recovery and not 4. <= start < 4.7:
            raise ValueError('Supported recovery needs to start before the final settling interval')
        if not a.native_supported_recovery and start > 1.8:
            raise ValueError('The native tape must cover lift and placement')
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    if newton_revision()!=run['newton_source']['revision']:
        raise ValueError('Use the recorded Newton revision')
    import numpy as np
    import torch
    import warp as wp
    import newton
    from scipy.spatial.transform import Rotation
    from wp_vbd.piper_soft_place_scene import build, phase, TABLE_TOP, CUBE_HALF, TOOL_OFFSET, DURATION, verify_recorded_asset
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.soft_surface_ports import native_state
    from wp_vbd.w1_bag_scene import deformation_metrics
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init();wp.set_device('cpu')
    def forbid(*args,**kwargs):
        raise AssertionError('Saved-state audit executes no dynamics')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        cls.__init__=forbid;cls.step=forbid
    material = run['physical_parameters']
    prepared = (a.recording / 'asset' if native else a.recording) / 'piper_prepared.urdf'
    asset = verify_recorded_asset(run['asset'], run['asset_sha256'], prepared)
    e=build(wp,newton,asset=asset,output=a.recording/'audit_asset',device='cpu',
        initialize_controls=False,friction=material['friction'], material_mu=material.get('material_mu', 5000.),
        material_lambda=material.get('material_lambda', 5000.))
    scene=export_model(e.model,run['solver_configuration'],'research.piper_soft_place',newton,run['physical_dt'],'cpu')
    scene.metadata['detection_motion_budget']=.012
    oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton)
    with np.load(a.recording/'trajectory.npz') as z:
        x=z['particle_position'].astype(np.float64);bodies=z['body_pose'];times=z['physical_time']
        velocity=z['particle_velocity']
        rest = z['particle_material_rest'].astype(np.float64) if native else x[0]
        saved_phases = z['phase'].tolist() if 'phase' in z and len(z['phase']) == len(times) - 1 else None
    if recovery:
        times = times + run['source_start_time_s']
    if len(times)<2:
        raise ValueError('Nonempty rollout required')
    tetrahedra = e.model.tet_indices.numpy()
    vertices=x[:,tetrahedra]
    dm=vertices[:,:,1:]-vertices[:,:,:1]
    reference = rest[tetrahedra]
    ratio=np.linalg.det(dm)/np.linalg.det(reference[:,1:]-reference[:,:1])
    shape=[deformation_metrics(rest,points) for points in x]
    from tet_energy_review import sample as sample_energy, peaks as energy_peaks
    material_energy, energy_times = sample_energy(e.model, x, velocity, times)
    center=x.mean(1)
    cube=bodies[:,e.payload_id]
    local=np.stack([(points-pose[:3])@Rotation.from_quat(pose[3:]).as_matrix() for points,pose in zip(x,cube)])
    after=times>=4.7-1e-8
    local_center=local.mean(1)
    gap=local[...,2].min(1)-.003-CUBE_HALF
    fingers=[i for i,label in enumerate(e.model.body_label) if label.rsplit('/',1)[-1] in ('link7','link8')]
    tool_body=next(i for i,label in enumerate(e.model.body_label) if label.rsplit('/',1)[-1]=='link6')
    wrist = bodies[:, tool_body]
    wrist_rotation = Rotation.from_quat(wrist[:, 3:])
    center_in_wrist = wrist_rotation.inv().apply(center - wrist[:, :3])
    phases = np.asarray(['initial', *(saved_phases if saved_phases is not None else
                                     [phase(float(time)) for time in times[:-1]])])
    rows=[]
    for index,(points,body) in enumerate(zip(x,bodies)):
        e.state_0.particle_q.assign(points.astype(np.float32));e.state_0.body_q.assign(body)
        state,com,_=native_state(e.model,e.state_0,wp)
        contacts=oracle.query(state)
        depth=contacts.soft.geometry(state,com)[-1][0]
        eligible=contacts.soft.mesh_force_filter(state,com)[0] if contacts.soft.mesh_force_filter is not None else torch.ones_like(depth,dtype=torch.bool)
        owner=contacts.soft.ports.owners[:,0]-e.model.particle_count
        robot=eligible&(owner>=0)&(owner<e.robot_bodies)
        support=eligible&(owner==e.payload_id)
        overlap=depth-contacts.soft.shape_margin
        robot_overlap = overlap.masked_fill(~robot, -torch.inf)
        robot_row = int(robot_overlap.argmax()) if bool(robot.any()) else None
        peak_robot_overlap = 0. if robot_row is None else max(0., float(robot_overlap[robot_row]))
        robot_link = (None if robot_row is None or peak_robot_overlap == 0. else
                      e.model.body_label[int(owner[robot_row])])
        rigid=contacts.rigid.geometry(scene,state)[-1][0]-contacts.rigid.physical_margin
        rigid_owners = contacts.rigid.owners[rigid.argmax()].tolist() if rigid.numel() else None
        finger_rows = [eligible & (owner == finger) for finger in fingers]
        # Saved-pose elastic proxy uses the physical overlap. The simulator's
        # effective gap, damping and coupled stick force require substep data.
        nominal_load = contacts.soft_material.stiffness * overlap.clamp_min(0.)
        cone_limit = contacts.soft_material.friction * nominal_load
        rows.append(dict(time=float(times[index]), phase=str(phases[index]),
            robot_soft_overlap_m=peak_robot_overlap, robot_soft_overlap_link=robot_link,
            cube_soft_overlap_m=max(0.,float(overlap[support].max())) if bool(support.any()) else 0.,
            rigid_overlap_m=max(0.,float(rigid.max())) if rigid.numel() else 0.,
            deepest_rigid_contact_owners=rigid_owners,
            finger_contacts=[int((mask & (depth > 0)).sum()) for mask in finger_rows],
            finger_physical_contacts=[int((mask & (overlap > 0)).sum()) for mask in finger_rows],
            finger_closest_surface_gap_m=[-float(overlap[mask].max()) if bool(mask.any()) else None for mask in finger_rows],
            finger_nominal_elastic_load_n=[float(nominal_load[mask].sum()) for mask in finger_rows],
            finger_nominal_tangent_capacity_n=[float(cone_limit[mask].sum()) for mask in finger_rows],
            com_local_to_wrist_m=center_in_wrist[index].tolist(),
            closest_cube_surface_gap_m=-float(overlap[support].max()) if bool(support.any()) else None,
            cube_contact_rows=int((support&(depth>0)).sum())))
        if index%60==0:print('geometry',index,'/',len(times)-1,flush=True)
    held=(times>=1.8)&(times<=2.9)
    stacked=bool(after.any() and (abs(local_center[after,:2])<.012).all()
        and (abs(local[after,:,:2])<CUBE_HALF+.005).all()
        and (abs(gap[after])<.005).all())
    tool=wrist_rotation[-1].apply(TOOL_OFFSET)+wrist[-1,:3]
    bilateral = np.asarray([len(row['finger_physical_contacts']) == 2
                            and all(row['finger_physical_contacts']) for row in rows])
    deformation_by_phase = {}
    for name in dict.fromkeys(phases):
        indices = np.flatnonzero(phases == name)
        phase_minimum = ratio[indices]
        frame, element = np.unravel_index(np.argmin(phase_minimum), phase_minimum.shape)
        loaded = indices[bilateral[indices]]
        excursion = (np.linalg.norm(center_in_wrist[loaded] - center_in_wrist[loaded[0]], axis=-1).max()
                     if len(loaded) >= 2 else None)
        deformation_by_phase[name] = dict(saved_states=len(indices),
            minimum_tet_volume_ratio=float(phase_minimum[frame, element]),
            minimum_volume_time_s=float(times[indices[frame]]), minimum_volume_tet_index=int(element),
            peak_nonrigid_rms_m=max(shape[index]['rms_m'] for index in indices),
            maximum_cube_soft_surface_overlap_m=max(rows[index]['cube_soft_overlap_m'] for index in indices),
            bilateral_physical_samples=len(loaded),
            material_energy=energy_peaks(material_energy[indices], energy_times[indices]),
            maximum_loaded_com_excursion_relative_to_wrist_m=float(excursion) if excursion is not None else None)
    reasons=[]
    if run['status']!='COMPLETE' or times[-1]<DURATION-1e-8:reasons.append('incomplete full task')
    if not np.isfinite(x).all() or not np.isfinite(bodies).all():reasons.append('nonfinite state')
    if ratio.min()<=0:reasons.append('inverted material')
    lift = float((x[held, :, 2].min(1) - .003 - TABLE_TOP).max()) if held.any() else None
    if a.native_supported_recovery:
        if not ((abs(local_center[:, :2]) < .012).all() and (abs(local[:, :, :2]) < CUBE_HALF + .005).all()
                and (abs(gap) < .005).all() and rows[0]['cube_contact_rows'] > 0):
            reasons.append('the recovery did not maintain the initial supported stack')
    elif lift is None or lift < .05:
        reasons.append('no whole-block lift above 5 cm')
    if not stacked:reasons.append('soft block is not stably above the rigid cube')
    if float(np.linalg.norm(velocity[-1],axis=-1).max())>.03:reasons.append('soft block has not settled')
    if np.linalg.norm(tool-center[-1])<.06:reasons.append('gripper has not withdrawn')
    if rows[-1]['cube_contact_rows']==0:reasons.append('no final support contact')
    if max(row['robot_soft_overlap_m'] for row in rows)>.004:reasons.append('large robot-soft overlap')
    if max(row['cube_soft_overlap_m'] for row in rows)>.004:reasons.append('large cube-soft overlap')
    result=dict(status='PASS' if not reasons else 'FAIL',reasons=reasons,recording=str(a.recording.resolve()),
        recording_mode=mode,
        physical_seconds=float(times[-1]),saved_states_checked=len(times),
        whole_block_peak_minimum_surface_table_clearance_m=(
            None if a.native_supported_recovery else float((x[:, :, 2].min(1) - .003 - TABLE_TOP).max())),
        final_soft_center_in_cube_frame_m=local_center[-1].tolist(),
        last_interval_maximum_footprint_radius_m=float(abs(local[after, :, :2]).max()) if after.any() else None,
        final_soft_surface_cube_top_gap_m=float(gap[-1]),last_interval_stacked=stacked,
        final_maximum_soft_vertex_speed_m_s=float(np.linalg.norm(velocity[-1],axis=-1).max()),
        gripper_final_soft_center_distance_m=float(np.linalg.norm(tool-center[-1])),
        nonrigid_rms_peak_m=max(value['rms_m'] for value in shape),
        nonrigid_maximum_displacement_m=max(value['maximum_m'] for value in shape),
        minimum_tet_volume_ratio=float(ratio.min()),maximum_tet_volume_ratio=float(ratio.max()),
        material_energy=energy_peaks(material_energy, energy_times),
        deformation_by_phase=deformation_by_phase,
        maximum_robot_soft_surface_overlap_m=max(row['robot_soft_overlap_m'] for row in rows),
        deepest_robot_soft_contact=max(rows, key=lambda row: row['robot_soft_overlap_m']),
        maximum_cube_soft_surface_overlap_m=max(row['cube_soft_overlap_m'] for row in rows),
        deepest_cube_soft_contact=max(rows, key=lambda row: row['cube_soft_overlap_m']),
        maximum_rigid_surface_overlap_m=max(row['rigid_overlap_m'] for row in rows),
        deepest_rigid_contact=max(rows, key=lambda row: row['rigid_overlap_m']),
        final_cube_contact_rows=rows[-1]['cube_contact_rows'],
        cube_translation_from_initial_m=(cube[-1,:3]-cube[0,:3]).tolist(),
        trajectory_sha256=hashlib.sha256((a.recording/'trajectory.npz').read_bytes()).hexdigest(),
        native_dynamics_calls=0,teacher_reads=0,optimizer_updates=0,
        finger_links=[e.model.body_label[finger] for finger in fingers],
        finger_load_scope='Elastic proxy from physical overlap at saved states. Actual substep loads also depend on solver gap, damping and friction history.',
        scope='Task and discrete native geometry at every saved state. Wrist-relative COM excursion includes material deformation.',
        energy_scope='Saved deformable body only. Gravitational and elastic potentials are relative to the first saved pose. Robot work, stored contact energy and numerical stabilization are outside these measurements.',
        samples=rows)
    if native:
        result['supported_recovery_only'] = a.native_supported_recovery
        result['source_start_time_s'] = float(times[0])
        result['recording_native_dynamics_calls'] = int(run['native_dynamics_calls'])
        result['run_sha256'] = hashlib.sha256((a.recording/'run.json').read_bytes()).hexdigest()
    if a.grasp_window:
        result['qualified_grasp_windows'] = []
        for first, last in a.grasp_window:
            samples = np.flatnonzero((times >= first - 1e-9) & (times <= last + 1e-9))
            observed = [rows[index] for index in samples]
            paired = sum(all(count > 0 for count in row['finger_physical_contacts']) for row in observed)
            fraction = paired / len(samples) if len(samples) else 0.
            peak = max((row['robot_soft_overlap_m'] for row in observed), default=None)
            minimum_volume = float(ratio[samples].min()) if len(samples) else 0.
            result['qualified_grasp_windows'].append(dict(
                requested_time_s=[first, last], states=len(samples), bilateral_states=paired,
                maximum_robot_soft_overlap_m=peak, minimum_tet_volume_ratio=minimum_volume,
                passed=(len(samples) >= 12 and fraction >= .80 and peak <= .004 and minimum_volume > 0.)))
    a.report.parent.mkdir(parents=True,exist_ok=True)
    a.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))


if __name__=='__main__':
    main()
