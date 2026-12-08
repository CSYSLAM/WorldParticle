"""Independently verify grasp, release and containment of a model bag tape."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def inside_shell(point,vertices,faces):
    """Odd ray intersections with an explicit cap over the open bag mouth."""
    import numpy as np
    direction=np.array([.317,.173,1.]);direction/=np.linalg.norm(direction)
    a=vertices[faces[:,0]];ab=vertices[faces[:,1]]-a;ac=vertices[faces[:,2]]-a
    cross=np.cross(np.broadcast_to(direction,ac.shape),ac);det=(ab*cross).sum(-1)
    valid=abs(det)>1e-12;inverse=np.where(valid,1/np.where(valid,det,1.),0.)
    offset=point-a;u=inverse*(offset*cross).sum(-1);q=np.cross(offset,ab)
    v=inverse*(q*direction).sum(-1);t=inverse*(q*ac).sum(-1)
    selected=valid&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>1e-8)
    hits=np.sort(t[selected]);unique=hits[np.r_[True,np.diff(hits)>1e-7]] if len(hits) else hits
    return len(unique)%2==1


def release_geometry(rest, bottom, rim, particles, payload, times, *, right_tool=None):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from wp_vbd.w1_bag_scene import deformation_metrics

    cube_corners = np.array(list(product((-.025, .025), repeat=3)))
    samples = []
    for target in (.85, 1.6, 2.15, 2.6, 2.85, 3.1, 3.15, 3.25, 3.35, 3.7, 4.2, 4.8):
        if not times[0] - 1e-9 <= target <= times[-1] + 1e-9:
            continue
        index = int(np.argmin(np.abs(times - target)))
        cloth, pose = particles[index], payload[index]
        mouth = cloth[rim]
        floor = cloth[bottom].mean(0)
        cube_bottom = (Rotation.from_quat(pose[3:]).apply(cube_corners) + pose[:3])[:, 2].min()
        mouth_center = mouth[:, :2].mean(0)
        lateral_offset = pose[:2] - mouth_center
        # This is the observed target used by the existing release controller.
        release_target = .5 * (mouth_center + floor[:2])
        sample = dict(time_s=float(times[index]), bag_nonrigid_rms_m=deformation_metrics(rest, cloth)['rms_m'],
                      mouth_height_span_m=float(np.ptp(mouth[:, 2])), mouth_center_xy_m=mouth_center.tolist(),
                      bag_floor_center_xy_m=floor[:2].tolist(), observed_release_target_xy_m=release_target.tolist(),
                      payload_xy_offset_from_rim_mean_m=lateral_offset.tolist(),
                      payload_rim_horizontal_offset_m=float(np.linalg.norm(lateral_offset)),
                      payload_bottom_height_minus_floor_mean_m=float(cube_bottom - floor[2]))
        if right_tool is not None:
            tool_xy = right_tool[index, :2]
            sample.update(right_tool_xy_offset_from_observed_target_m=(tool_xy - release_target).tolist(),
                          payload_xy_offset_from_right_tool_m=(pose[:2] - tool_xy).tolist())
        samples.append(sample)
    return samples


def paper_table_clearance(particles, faces, times):
    import numpy as np
    from wp_vbd.w1_bag_scene import TABLE_BOUNDS, TABLE_TOP
    from wp_vbd.w1_table_clearance import clip_to_table

    low = np.asarray(TABLE_BOUNDS)[::2]
    high = np.asarray(TABLE_BOUNDS)[1::2]
    gaps, frames = [], []
    for frame, positions in enumerate(particles):
        triangles = positions.astype(np.float64)[faces]
        xy = triangles[..., :2]
        inside = ((xy >= low) & (xy <= high)).all(-1)
        gap = float(triangles[..., 2][inside].min() - TABLE_TOP) if inside.any() else float('inf')
        intersects = (xy.max(1) >= low).all(-1) & (xy.min(1) <= high).all(-1)
        for triangle in triangles[intersects & ~inside.all(-1) & (triangles[..., 2].min(1) - TABLE_TOP < gap)]:
            clipped = clip_to_table(triangle, TABLE_BOUNDS)
            if len(clipped):
                gap = min(gap, float(clipped[:, 2].min() - TABLE_TOP))
        if np.isfinite(gap):
            frames.append(frame)
            gaps.append(gap)
    worst = int(np.argmin(gaps)) if gaps else None
    return dict(frames_over_table=len(frames), frames_below_table=sum(gap < -1e-8 for gap in gaps),
                maximum_penetration_m=max(0., -gaps[worst]) if worst is not None else None,
                worst_time_s=float(times[frames[worst]]) if worst is not None else None,
                scope='Saved paper triangles clipped to the tabletop footprint. Geometric midsurface clearance.')


def measure_finger_geometry(run, particles, poses, times, *, velocities=None, measure_payload=False, payload_end_s=3.,
                            measure_backed_paper=False):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import torch
    from wp_vbd.newton_source import activate_newton_source, newton_revision

    activate_newton_source()
    import newton
    import warp as wp
    from wp_vbd.soft_surface_ports import native_state
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.w1_bag_scene import TABLE_BOUNDS, TABLE_TOP, build, paper_shell, solver_configuration

    asset = Path(run['asset'])
    with asset.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != run['asset_sha256']:
            raise ValueError('W1 bag robot geometry has changed')
    if run['newton_source']['revision'] != newton_revision():
        raise ValueError('Use the same Newton revision as the bag recording')
    torch.set_num_threads(1)
    wp.init()
    with TemporaryDirectory(prefix='wp-bag-finger-geometry-') as output:
        example = build(wp, newton, asset=asset, output=output, device='cpu', initialize_controls=False,
                        bag_material=run.get('bag_material'),
                        **{key: run[key] for key in ('friction', 'bag_profile', 'bag_grip')})
    model = example.model
    configuration = run.get('solver_configuration') or solver_configuration(newton)
    if configuration['particle_enable_self_contact']:
        configuration = {**configuration, 'particle_enable_self_contact': False}
    scene = export_model(model, configuration, run['scene'], newton, run['physical_dt'], 'cpu')
    scene.metadata['detection_motion_budget'] = run.get('detection_motion_budget_m', .012)
    oracle = SurfaceJointCollisionOracle(model, scene, wp, newton)
    fingers = [index + model.particle_count for index, name in enumerate(model.body_label)
               if name.rsplit('/', 1)[-1].lower().startswith('left') and 'finger' in name.lower()]
    if len(fingers) != 2 or particles.shape[1] != model.particle_count or poses.shape[1] != model.body_count:
        raise ValueError('W1 bag recording and the two rebuilt left fingers must match')
    nearest = []
    payload_samples = []
    left_material_witnesses = None
    backed_samples = []
    table_samples = []
    release_contacts = []
    payload = run['payload_body_id'] + model.particle_count if measure_payload or measure_backed_paper else None
    if measure_backed_paper:
        cube_centers = poses[:, run['payload_body_id'], :3].astype(np.float64)
        cube_velocity = np.diff(cube_centers, axis=0) / np.diff(times)[:, None]
        table = model.shape_label.index('packing_table')
        _, _, bottom, rim = paper_shell()
        bottom_points = particles[:, bottom, :].astype(np.float64)
        bottom_center = bottom_points.mean(1)
        rim_center = particles[:, rim, :].astype(np.float64).mean(1)
        bottom_gap = bottom_points[..., 2] - TABLE_TOP - model.particle_radius.numpy()[bottom]
    if measure_payload:
        right_fingers = [index + model.particle_count for index, name in enumerate(model.body_label)
                         if name.rsplit('/', 1)[-1].lower().startswith('right') and 'finger' in name.lower()]
        if len(right_fingers) != 2:
            raise ValueError('Payload geometry requires the two rebuilt right fingers')
    checked = np.flatnonzero(times >= 1. - 1e-9)
    with torch.no_grad():
        for index in checked:
            example.state_0.particle_q.assign(particles[index])
            example.state_0.body_q.assign(poses[index])
            state, com, _ = native_state(model, example.state_0, wp)
            contacts = oracle.query(state)
            soft = contacts.soft
            points, _, depth = soft.geometry(state, com, jacobian=False)
            physical_depth = depth[0] - soft.shape_margin
            eligible = contacts.soft_material.stiffness > 0.
            if soft.mesh_force_filter is not None:
                eligible = eligible & soft.mesh_force_filter(state, com)[0]
            owner = soft.ports.owners[:, 0]
            if measure_backed_paper:
                table_rows = eligible & (soft.shape == table) & (soft.normal[:, 2] > .7)
                stiffness = contacts.soft_material.stiffness[table_rows]
                pressure = stiffness * physical_depth[table_rows].clamp_min(0.)
                nominal_pressure = stiffness * depth[0, table_rows].clamp_min(0.)
                bottom_speed = None
                if index:
                    displacement = bottom_center[index, :2] - bottom_center[index - 1, :2]
                    bottom_speed = float(np.linalg.norm(displacement) / (times[index] - times[index - 1]))
                sample = dict(
                    time_s=float(times[index]),
                    loaded_rows=int((pressure > 0.).sum()),
                    elastic_upward_load_proxy_n=float(pressure @ soft.normal[table_rows, 2]),
                    nominal_upward_load_proxy_n=float(nominal_pressure @ soft.normal[table_rows, 2]),
                    nominal_tangent_capacity_proxy_n=float(nominal_pressure @ contacts.soft_material.friction[table_rows]),
                    bottom_xy_displacement_m=(bottom_center[index, :2] - bottom_center[0, :2]).tolist(),
                    rim_xy_displacement_m=(rim_center[index, :2] - rim_center[0, :2]).tolist(),
                    minimum_bottom_surface_gap_m=float(bottom_gap[index].min()),
                    median_bottom_surface_gap_m=float(np.median(bottom_gap[index])),
                    bottom_vertices_at_table=int((bottom_gap[index] <= 0.).sum()),
                    bottom_xy_interval_speed_m_s=bottom_speed)
                if velocities is not None:
                    sample['mean_bottom_vertical_speed_m_s'] = float(velocities[index, bottom, 2].mean())
                if velocities is not None and bool((pressure > 0.).any()):
                    corners = soft.ports.ids[table_rows, 1:]
                    weights = soft.ports.weights[table_rows, 1, 1:]
                    vertex_rates = torch.as_tensor(velocities[index], dtype=weights.dtype)
                    paper_rate = (vertex_rates[corners] * weights[..., None]).sum(1)
                    normal = soft.normal[table_rows]
                    tangent_rate = paper_rate - (paper_rate * normal).sum(-1, keepdim=True) * normal
                    sample['pressure_weighted_paper_tangent_speed_m_s'] = float(pressure @ tangent_rate.norm(dim=-1) / pressure.sum())
                table_samples.append(sample)
            finger_masks = [eligible & (owner == finger) for finger in fingers]
            nearest.append([float(-physical_depth[active].max()) if bool(active.any()) else None
                            for active in finger_masks])
            if left_material_witnesses is None and all(gap is not None and gap < 0. for gap in nearest[-1]):
                left_material_witnesses = []
                for finger, mask in zip(fingers, finger_masks, strict=True):
                    row = physical_depth.masked_fill(~mask, -torch.inf).argmax()
                    left_material_witnesses.append(dict(
                        finger=finger - model.particle_count, index=index,
                        particles=soft.ports.ids[row, 1:].cpu().numpy(),
                        weights=soft.ports.weights[row, 1, 1:].cpu().numpy(),
                        normal=soft.normal[row].cpu().numpy()))
            if measure_backed_paper and times[index] >= 4.2 - 1e-9:
                paper_x, paper_y, paper_z = points[0, :, 1].unbind(-1)
                xmin, xmax, ymin, ymax = TABLE_BOUNDS
                paper_contacts = eligible & (owner == payload)
                upward_contacts = paper_contacts & (soft.normal[:, 2] < -.7)
                backed = (upward_contacts
                          & (paper_x >= xmin) & (paper_x <= xmax) & (paper_y >= ymin) & (paper_y <= ymax)
                          & (paper_z <= TABLE_TOP + .0024))
                loaded = backed & (physical_depth > 0.)
                other = upward_contacts & ~backed & (physical_depth > 0.)
                nominal_other = upward_contacts & ~backed & (depth[0] > 0.)
                compression = physical_depth[loaded]
                candidate_gaps = -physical_depth[backed]
                upward_load = (compression * contacts.soft_material.stiffness[loaded]
                               * -soft.normal[loaded, 2]).sum()
                other_load = (physical_depth[other] * contacts.soft_material.stiffness[other]
                              * -soft.normal[other, 2]).sum()
                nominal_other_load = (depth[0, nominal_other] * contacts.soft_material.stiffness[nominal_other]
                                      * -soft.normal[nominal_other, 2]).sum()
                nominal_paper_normal = depth[0, paper_contacts].clamp_min(0.) * contacts.soft_material.stiffness[paper_contacts]
                paper_force_z = -soft.normal[paper_contacts, 2]
                paper_friction_z = (1. - paper_force_z.square()).clamp_min(0.).sqrt()
                rigid = contacts.rigid
                payload_rigid = (rigid.owners == payload).any(-1)
                rigid_depth = rigid.geometry(scene, state)[-1][0, payload_rigid].clamp_min(0.)
                rigid_stiffness = rigid.material[payload_rigid]
                payload_side = (rigid.owners[payload_rigid, 1] == payload).to(rigid_depth.dtype) * 2. - 1.
                rigid_force_z = rigid.normal[payload_rigid, 2] * payload_side
                rigid_friction_z = (1. - rigid_force_z.square()).clamp_min(0.).sqrt()
                paper_elastic_z = (nominal_paper_normal * paper_force_z).sum()
                paper_cone_z = (nominal_paper_normal * contacts.soft_material.friction[paper_contacts] * paper_friction_z).sum()
                rigid_loads = rigid_depth * rigid_stiffness
                rigid_z = rigid_loads * rigid_force_z
                rigid_cone = rigid_loads * rigid.mu[payload_rigid] * rigid_friction_z
                pairs = rigid.owners[payload_rigid]
                other_owners = torch.where(pairs[:, 0] == payload, pairs[:, 1], pairs[:, 0])
                rigid_support = {}
                for body in torch.unique(other_owners[rigid_loads > 0.]).tolist():
                    label = 'world' if body == scene.world else str(model.body_label[body - model.particle_count])
                    rows = other_owners == body
                    rigid_support[label] = dict(elastic_vertical_n=float(rigid_z[rows].sum()),
                                                vertical_friction_cap_n=float(rigid_cone[rows].sum()))
                backed_samples.append(dict(time_s=float(times[index]), loaded_rows=len(compression),
                                           candidate_rows=len(candidate_gaps),
                                           nearest_signed_gap_m=(float(candidate_gaps.min())
                                                                 if len(candidate_gaps) else None),
                                           elastic_upward_load_n=float(upward_load),
                                           other_upward_rows=int(other.sum()),
                                           other_elastic_upward_load_n=float(other_load),
                                           nominal_other_upward_rows=int(nominal_other.sum()),
                                           nominal_other_upward_load_n=float(nominal_other_load),
                                           nominal_cube_vertical_elastic_force_n=float(paper_elastic_z + rigid_z.sum()),
                                           nominal_cube_vertical_friction_cap_n=float(paper_cone_z + rigid_cone.sum()),
                                           nominal_cube_paper_vertical_elastic_force_n=float(paper_elastic_z),
                                           nominal_cube_paper_vertical_friction_cap_n=float(paper_cone_z),
                                           nominal_cube_rigid_contacts=rigid_support,
                                           highest_nominal_other_support_above_table_m=(
                                               float((paper_z[nominal_other] - TABLE_TOP).max())
                                               if bool(nominal_other.any()) else None),
                                           closest_other_loaded_height_above_table_m=(
                                               float((paper_z[other] - TABLE_TOP).min()) if bool(other.any()) else None),
                                           maximum_compression_m=float(compression.max()) if len(compression) else 0.))
            grasp_sample = measure_payload and times[index] <= payload_end_s + 1e-9
            release_sample = measure_backed_paper and 3.05 - 1e-9 <= times[index] <= 4.2 + 1e-9
            if grasp_sample or release_sample:
                rigid = contacts.rigid
                depth = rigid.geometry(scene, state)[-1][0] - rigid.physical_margin
                payload_rows = (rigid.owners == payload).any(-1) & (rigid.material > 0.)
            if release_sample:
                rigid_loaded = payload_rows & (depth > 0.)
                paper_loaded = eligible & (owner == payload) & (physical_depth > 0.)
                other_owner = rigid.owners[rigid_loaded]
                other_owner = torch.unique(other_owner[other_owner != payload]).tolist()
                labels = ['world' if index == scene.world else str(model.body_label[index - model.particle_count])
                          for index in other_owner]
                paper_depth = physical_depth[paper_loaded]
                paper_normal = soft.normal[paper_loaded]
                # The paper receives the normal along soft.normal, so the
                # cube receives the opposite reaction. This saved-pose proxy
                # excludes friction, damping and the substep impulse history.
                reaction = -(paper_normal * (paper_depth * contacts.soft_material.stiffness[paper_loaded])[:, None])
                upward = paper_normal[:, 2] < -.7
                side = paper_normal[:, 2].abs() <= .7
                release_contacts.append(dict(time_s=float(times[index]), rigid_loaded_owners=labels,
                    cube_center_m=cube_centers[index].tolist(),
                    cube_average_velocity_from_previous_pose_m_s=cube_velocity[index - 1].tolist(),
                    paper_loaded_rows=len(paper_depth), paper_side_rows=int(side.sum()),
                    paper_upward_rows=int(upward.sum()),
                    paper_elastic_cube_reaction_proxy_n=reaction.sum(0).tolist(),
                    side_paper_elastic_cube_reaction_proxy_n=reaction[side].sum(0).tolist(),
                    maximum_cube_paper_overlap_m=float(paper_depth.max()) if len(paper_depth) else 0.))
            if grasp_sample:
                gaps = []
                for finger in right_fingers:
                    rows = payload_rows & (rigid.owners == finger).any(-1)
                    gaps.append(float(-depth[rows].max()) if bool(rows.any()) else None)
                payload_samples.append(dict(time_s=float(times[index]), nearest_signed_gaps_m=gaps))
    bilateral = sum(all(gap is not None and gap <= 0. for gap in pair) for pair in nearest)
    result = dict(sample_count=len(checked), bilateral_physical_witness_samples=bilateral,
                  bilateral_physical_witness_fraction=bilateral / len(checked) if len(checked) else None,
                  maximum_left_jaw_paper_overlap_m=max((max(0., -gap) for pair in nearest for gap in pair
                                                       if gap is not None), default=None),
                  samples=[dict(time_s=float(times[index]), nearest_signed_gaps_m=pair)
                           for index, pair in zip(checked, nearest, strict=True)])
    if left_material_witnesses is not None:
        tracks = []
        for witness in left_material_witnesses:
            index = witness['index']
            points = (particles[index:, witness['particles']] * witness['weights'][None, :, None]).sum(1)
            finger_poses = poses[index:, witness['finger']]
            frames = Rotation.from_quat(finger_poses[:, 3:]).inv()
            local = frames.apply(points - finger_poses[:, :3])
            normal = frames[0].apply(witness['normal'])
            shift = local - local[0]
            tangent = shift - (shift @ normal)[:, None] * normal
            tracks.append(float(np.linalg.norm(tangent, axis=-1).max()))
        result['tracked_paper_tangent_excursion_m'] = tracks
        result['tracked_paper_from_s'] = float(times[left_material_witnesses[0]['index']])
        result['tracked_paper_scope'] = 'Motion of the same material witnesses in each jaw frame, including deformation.'
    if measure_payload:
        held = [row['time_s'] for row in payload_samples
                if all(gap is not None and gap <= 0. for gap in row['nearest_signed_gaps_m'])]
        result['right_payload_geometry'] = dict(sample_count=len(payload_samples), samples=payload_samples,
            audited_through_s=payload_end_s, bilateral_physical_witness_samples=len(held),
            last_bilateral_physical_witness_s=held[-1] if held else None,
            maximum_right_jaw_cube_overlap_m=max((max(0., -gap) for row in payload_samples
                                                  for gap in row['nearest_signed_gaps_m'] if gap is not None), default=None))
    if measure_backed_paper:
        cube_mass = float(model.body_mass.numpy()[run['payload_body_id']])
        gravity = model.gravity.numpy().reshape(-1, 3)[0]
        result['table_paper_motion'] = dict(samples=table_samples,
            scope='Saved paper motion and elastic support geometry. Nominal load includes the solver contact margin. Capacity is an upper bound on friction from eligible rows.')
        result['payload_table_backed_paper_geometry'] = dict(
            samples=backed_samples, loaded_frames=sum(bool(row['loaded_rows']) for row in backed_samples),
            frames_with_candidates=sum(bool(row['candidate_rows']) for row in backed_samples),
            frames_with_other_upward_load=sum(bool(row['other_upward_rows']) for row in backed_samples),
            peak_other_elastic_upward_load_n=max((row['other_elastic_upward_load_n'] for row in backed_samples), default=None),
            frames_with_nominal_other_upward_load=sum(bool(row['nominal_other_upward_rows']) for row in backed_samples),
            peak_nominal_other_upward_load_n=max((row['nominal_other_upward_load_n'] for row in backed_samples), default=None),
            highest_nominal_other_support_above_table_m=max((row['highest_nominal_other_support_above_table_m']
                for row in backed_samples if row['highest_nominal_other_support_above_table_m'] is not None), default=None),
            cube_weight_n=float(-gravity[2] * cube_mass),
            maximum_nominal_cube_vertical_elastic_force_n=max((row['nominal_cube_vertical_elastic_force_n']
                for row in backed_samples), default=None),
            maximum_nominal_cube_vertical_friction_cap_n=max((row['nominal_cube_vertical_friction_cap_n']
                for row in backed_samples), default=None),
            nominal_load_scope='Elastic proxy from saved geometry with the solver contact margin, excluding damping and friction.',
            maximum_compression_m=max((row['maximum_compression_m'] for row in backed_samples), default=None))
        result['payload_release_contacts'] = release_contacts
        free = [row for row in release_contacts if not row['rigid_loaded_owners']]
        result['payload_release_motion'] = dict(
            first_paper_contact_s=next((row['time_s'] for row in free if row['paper_loaded_rows']), None),
            first_side_paper_contact_s=next((row['time_s'] for row in free if row['paper_side_rows']), None),
            first_upward_paper_contact_s=next((row['time_s'] for row in free if row['paper_upward_rows']), None),
            peak_horizontal_speed_m_s=max((float(np.linalg.norm(row['cube_average_velocity_from_previous_pose_m_s'][:2]))
                                         for row in free), default=None))
        if velocities is not None:
            scene.periodic_bending = run.get('periodic_bending', False)
            from shell_energy_review import sampled_energy
            result['paper_material_energy'] = sampled_energy(scene, particles, velocities, times,
                scope='Paper kinetic, gravity, membrane and bending energy from saved states. Gripper and payload work are unmeasured.')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--native-reference',action='store_true',
                        help='Check cube containment on an independently integrated native tape')
    parser.add_argument('--recompute-finger-geometry', action='store_true',
                        help='Independently query the actual finger and paper geometry in each saved state')
    parser.add_argument('--recompute-backed-paper-geometry', action='store_true',
                        help='Include the late payload contact with table-backed paper at saved states')
    parser.add_argument('--recompute-payload-grasp', action='store_true',
                        help='Measure both rigid fingers and the payload through the authored release phase')
    parser.add_argument('--baseline-geometry-report', type=Path,
                        help='Also require the independently measured baseline bilateral contact coverage')
    args=parser.parse_args()
    if args.baseline_geometry_report is not None and args.native_reference:
        parser.error('Compare baseline contact coverage on a complete model recording')
    import numpy as np
    from scipy.spatial.transform import Rotation
    from wp_vbd.w1_bag_scene import fit_bag, paper_shell, recording_acceptance
    folder=args.recording.resolve();run=json.loads((folder/'run.json').read_text())
    if args.native_reference:
        if (run['mode'] not in ('continuous_pure_vbd_teacher','continuous_pure_vbd_continuation')
                or run['status'] != 'COMPLETE' or run['nn_backbone_calls'] or not run['native_dynamics_calls']
                or not run['endpoint_audit']['valid']):
            raise ValueError('Audited native W1 bag dynamics required')
    else:
        quality=json.loads((folder/'quality.json').read_text())
        assert run['mode']=='shared_network_inference' and run['status']=='COMPLETE'
        assert not any(run['forbidden_solver_calls'].values()) and run['teacher_trajectory_reads']==0 and run['optimizer_updates']==0
        assert run['full_authored_timeline_recorded']
    with np.load(folder/'trajectory.npz') as tape:
        particles=tape['particle_position'];poses=tape['body_pose'];times=tape['physical_time'];targets=tape['motor_target']
        velocities = tape['particle_velocity'] if args.recompute_backed_paper_geometry and 'particle_velocity' in tape else None
        right_tool = tape['tool_position'][:, 1] if 'tool_position' in tape else None
    assert len(times)==len(particles)==len(poses)==run['frames_completed']+1
    assert np.isfinite(particles).all() and np.isfinite(poses).all()
    rest,faces,bottom,rim=paper_shell();order=np.argsort(np.arctan2(rest[rim,1],rest[rim,0]))
    ring=rim[order];center=len(rest)
    caps=np.column_stack((ring,np.roll(ring,-1),np.full(len(ring),center)))
    closed=np.concatenate((faces,caps));inside=[];surface_inside=[];speeds=[]
    # Allow a 2 mm surface/contact tolerance by checking a shrunken cube.
    corners=np.array([[a,b,c] for a in (-.023,.023) for b in (-.023,.023) for c in (-.023,.023)])
    # Test edge and face centers as well, since the deformed bag can be concave.
    between_corners = np.array([point for point in product((-.023, 0., .023), repeat=3)
                                if 0. in point and any(point)])
    start = run.get('source_start_time_s', 0.)
    final_interval = times + start >= 4.2 - 1e-9
    release_samples = release_geometry(rest, bottom, rim, particles, poses[:, run['payload_body_id']], times + start,
                                       right_tool=right_tool)
    table_clearance = paper_table_clearance(particles, faces, times + start)
    deformation = [fit_bag(rest, points)[-1] for points in particles]
    paper_shape = dict(final_nonrigid_rms_m=deformation[-1], peak_nonrigid_rms_m=max(deformation))
    for i in np.flatnonzero(final_interval):
        vertices=np.vstack((particles[i],particles[i,ring].mean(0)))
        pose=poses[i,run['payload_body_id']];rotation=Rotation.from_quat(pose[3:])
        points=rotation.apply(corners)+pose[:3]
        corner_inside = all(inside_shell(point,vertices,closed) for point in points)
        inside.append(corner_inside)
        points = rotation.apply(between_corners) + pose[:3]
        surface_inside.append(corner_inside and all(inside_shell(point,vertices,closed) for point in points))
        if i:speeds.append(float(np.linalg.norm(poses[i,run['payload_body_id'],:3]-poses[i-1,run['payload_body_id'],:3])/(times[i]-times[i-1])))
    if args.native_reference:
        complete = times[-1] + start >= 4.8 - 1e-9
        result = {'status':'PASS' if complete and surface_inside and all(surface_inside) else 'FAIL',
                  'recording':str(folder),'inside_final_interval_frames':sum(inside),
                  'final_interval_frames':len(inside),'source_start_time_s':start,
                  'surface_inside_final_interval_frames':sum(surface_inside),
                  'cube_surface_tolerance_m':.002,'original_final_interval_complete':bool(complete),
                  'release_geometry_samples':release_samples,'paper_shape':paper_shape,'paper_table_clearance':table_clearance,
                  'source_trajectory_sha256':hashlib.sha256((folder/'trajectory.npz').read_bytes()).hexdigest()}
        if args.recompute_finger_geometry or args.recompute_backed_paper_geometry or args.recompute_payload_grasp:
            result['left_finger_geometry'] = measure_finger_geometry(run, particles, poses, times + start,
                velocities=velocities,
                measure_payload=True, payload_end_s=3.35 if args.recompute_payload_grasp else 3.,
                measure_backed_paper=args.recompute_backed_paper_geometry)
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
        if result['status']!='PASS':sys.exit(1)
        return
    forces=json.loads((folder/'grasp_forces.json').read_text());hold=[r for r in forces if r['time']>=1.-1e-9]
    bilateral=[min(r['left_finger_normal_load_N'])>1e-4 for r in hold]
    fraction=float(np.mean(bilateral)) if bilateral else 0.
    # Paper shell edges must be exactly shared and the mouth the sole boundary.
    edges=np.sort(np.concatenate((closed[:,[0,1]],closed[:,[1,2]],closed[:,[2,0]])),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True);assert (counts==2).all()
    contained = bool(surface_inside and all(surface_inside))
    task_passed=bool(contained and fraction>.5)
    quality_passed = recording_acceptance(quality, contained=contained) and (
        quality['minimum_robot_visual_table_clearance_m'] >= -.001)
    result={'status':'PASS' if task_passed and quality_passed else 'FAIL',
            'containment_and_grasp_checks_passed':task_passed,
            'recording_quality_passed':quality_passed,
            'recorded_fitted_bag_quality_passed':bool(quality['accepted']),
            'fitted_bag_containment_passed':bool(quality['cube_contained_in_fitted_bag']),
            'visible_material_deformation':bool(quality.get('visible_material_deformation',False)),
            'all_checked_cube_corners_inside_actual_capped_shell':bool(inside and all(inside)),
            'all_checked_cube_surface_samples_inside_actual_capped_shell':contained,
            'surface_inside_final_interval_frames':sum(surface_inside),
            'final_interval_frames_checked':len(inside),'cube_surface_tolerance_m':.002,
            'left_bilateral_contact_fraction_after_grasp':fraction,
            'contact_samples_after_grasp':len(hold),
            'contact_sample_interval_s':[hold[0]['time'],hold[-1]['time']] if hold else None,
            'maximum_contact_sample_gap_s':max((b['time']-a['time'] for a,b in zip(hold,hold[1:])),default=None),
            'minimum_robot_visual_table_clearance_m':quality['minimum_robot_visual_table_clearance_m'],
            'last_interval_maximum_cube_speed_m_s':max(speeds) if speeds else None,
            'release_geometry_samples':release_samples,'paper_shape':paper_shape,'paper_table_clearance':table_clearance,
            'source_trajectory_sha256':hashlib.sha256((folder/'trajectory.npz').read_bytes()).hexdigest(),
            'geometry_cap_is_verification_only':True,'no_physics_steps_during_verification':True}
    if (args.recompute_finger_geometry or args.recompute_backed_paper_geometry
            or args.recompute_payload_grasp or args.baseline_geometry_report is not None):
        result['left_finger_geometry'] = measure_finger_geometry(
            run, particles, poses, times, velocities=velocities, measure_payload=args.recompute_payload_grasp, payload_end_s=3.35,
            measure_backed_paper=args.recompute_backed_paper_geometry)
    if args.baseline_geometry_report is not None:
        source = args.baseline_geometry_report
        baseline = json.loads(source.read_text())
        geometry = baseline['left_finger_geometry']
        actual = result['left_finger_geometry']
        reference_clock = [item['time_s'] for item in geometry['samples']]
        actual_clock = [item['time_s'] for item in actual['samples']]
        if (baseline.get('no_physics_steps_during_verification') is not True
                or not baseline.get('all_checked_cube_surface_samples_inside_actual_capped_shell')
                or len(reference_clock) != len(actual_clock) or not len(actual_clock)
                or not np.allclose(actual_clock, reference_clock, atol=1e-8, rtol=0.)):
            raise ValueError('A matched independent baseline geometry report is required')
        reference_count = geometry['bilateral_physical_witness_samples']
        live_count = actual['bilateral_physical_witness_samples']
        passed = live_count >= reference_count
        result['baseline_contact_coverage'] = {
            'report': str(source.resolve()),
            'trajectory_sha256': baseline['source_trajectory_sha256'],
            'sample_count': len(actual_clock),
            'baseline_bilateral_samples': reference_count,
            'candidate_bilateral_samples': live_count,
            'status': 'PASS' if passed else 'FAIL',
        }
        if not passed:
            result['status'] = 'FAIL'
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if result['status']!='PASS':sys.exit(1)


if __name__=='__main__':main()
