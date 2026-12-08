"""Measure saved W1 dual-grasp slip, contact and deformation against native VBD."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def measure(recording, run, indices, example, oracle, wp, witness_window=None):
    import torch
    from wp_vbd.soft_surface_ports import native_state
    from wp_vbd.w1_dual_grasp_scene import command, scene_settings
    from tet_energy_review import peaks as energy_peaks, sample as sample_energy

    model = example.model
    tags = [tag.rsplit('/', 1)[-1].lower() for tag in model.body_label]
    jaws = [[i for i, tag in enumerate(tags) if tag.startswith(side) and 'finger' in tag]
            for side in ('left', 'right')]
    if any(len(pair) != 2 for pair in jaws):
        raise ValueError(f'Expected two moving fingers on each hand: {jaws}')
    with np.load(recording / 'trajectory.npz', allow_pickle=False) as tape:
        times = tape['physical_time'][indices]
        body = tape['body_pose'][indices]
        x = tape['particle_position'][indices]
        velocity = tape['particle_velocity'][indices] if 'particle_velocity' in tape else None
        tets = tape['tets']
        rest = model.particle_q.numpy()
    count = model.particle_count
    rigid_id = run['payload_body_id']
    hold = times >= scene_settings(run['style'])['hold_start'] - 1e-9
    if not hold.any():
        raise ValueError('A complete W1 hold is required')
    mass = model.particle_mass.numpy()
    soft_com = np.average(x, axis=1, weights=mass)
    relative = []
    tangent_excursion = []
    normal_excursion = []
    carriers = {}
    phase = [command(float(time) + 1e-9, release=run['release'], style=run['style'])[-1] for time in times]
    transitions = [0, *(index for index in range(1, len(phase)) if phase[index] != phase[index - 1]), len(phase) - 1]
    for name, center, fingers in zip(('rigid', 'soft'), (body[:, rigid_id, :3], soft_com), jaws, strict=True):
        midpoint = body[:, fingers, :3].mean(1)
        frame = Rotation.from_quat(body[:, fingers[0], 3:]).inv()
        local = frame.apply(center - midpoint)[hold]
        axis = frame.apply(body[:, fingers[1], :3] - body[:, fingers[0], :3])[hold][0]
        axis_length = np.linalg.norm(axis)
        if axis_length <= 1e-9:
            raise ValueError('The physical jaw centers must define a pinch axis')
        axis /= axis_length
        shift = local - local[0]
        normal = shift @ axis
        tangent = shift - normal[:, None] * axis
        relative.append(float(np.linalg.norm(shift, axis=-1).max()))
        tangent_excursion.append(float(np.linalg.norm(tangent, axis=-1).max()))
        normal_excursion.append(float(np.abs(normal).max()))
        offsets = center[:, 2] - midpoint[:, 2]
        carriers[name] = {
            'initial_jaw_midpoint_m': midpoint[0].tolist(),
            'terminal_jaw_midpoint_m': midpoint[-1].tolist(),
            'terminal_jaw_rise_m': float(midpoint[-1, 2] - midpoint[0, 2]),
            'terminal_payload_offset_from_jaws_m': float(offsets[-1]),
            'payload_offset_change_from_initial_m': float(offsets[-1] - offsets[0]),
            'payload_offset_change_during_hold_m': float(offsets[hold][-1] - offsets[hold][0]),
            'phase_transitions': [
                {'time_s': float(times[index]), 'phase': phase[index],
                 'jaw_rise_m': float(midpoint[index, 2] - midpoint[0, 2]),
                 'payload_offset_m': float(offsets[index])}
                for index in transitions
            ],
        }
    relative_rotation = (Rotation.from_quat(body[hold, jaws[0][0], 3:]).inv()
                         * Rotation.from_quat(body[hold, rigid_id, 3:]))
    largest_turn = (relative_rotation[0].inv() * relative_rotation).magnitude().max()
    tetrahedra = x[:, tets].astype(np.float64)
    rest_tets = rest[tets].astype(np.float64)
    rest_edges = (rest_tets[:, 1:] - rest_tets[:, :1]).swapaxes(-1, -2)
    edges = (tetrahedra[:, :, 1:] - tetrahedra[:, :, :1]).swapaxes(-1, -2)
    deformation = edges @ np.linalg.inv(rest_edges)
    stretches = np.linalg.svd(deformation, compute_uv=False)
    volume = np.linalg.det(deformation)
    rest_volume = np.abs(np.linalg.det(rest_edges))
    total_volume_ratio = np.average(volume, axis=-1, weights=rest_volume)
    distortion = np.square(deformation).sum(axis=(-1, -2)) - 3. * np.maximum(volume, 1e-6) ** (2. / 3.)
    deformation_by_phase = {}
    phases = np.asarray(phase)
    energy = None
    if velocity is not None:
        energy, energy_times = sample_energy(model, x, velocity, times)
    for name in dict.fromkeys(phase):
        frames = np.flatnonzero(phases == name)
        stretch = stretches[frames, :, 0]
        stretch_frame, stretch_tet = np.unravel_index(stretch.argmax(), stretch.shape)
        deformation_by_phase[name] = {
            'maximum_principal_stretch': float(stretch[stretch_frame, stretch_tet]),
            'maximum_stretch_time_s': float(times[frames[stretch_frame]]),
            'maximum_stretch_tet': int(stretch_tet),
            'minimum_tet_ratio': float(volume[frames].min()),
            'maximum_tet_distortion': float(distortion[frames].max()),
            'minimum_payload_volume_ratio': float(total_volume_ratio[frames].min()),
        }
        if energy is not None:
            deformation_by_phase[name]['material_energy'] = energy_peaks(energy[frames], energy_times[frames])

    peaks = dict(rigid_jaw=0., rigid_support=0., soft_jaw=0., soft_support=0.)
    peak_times = dict.fromkeys(peaks)
    bilateral = dict(rigid=0, soft=0)
    physical_bilateral = dict(rigid=0, soft=0)
    hold_witnesses = []
    window_witnesses = []
    with torch.no_grad():
        for time, position, pose, holding in zip(times, x, body, hold, strict=True):
            example.state_0.particle_q.assign(position)
            example.state_0.body_q.assign(pose)
            state, com, _ = native_state(model, example.state_0, wp)
            contacts = oracle.query(state)
            rigid, soft = contacts.rigid, contacts.soft
            _, _, _, rigid_surface, rigid_depth = rigid.geometry(oracle.scene, state)
            rigid_depth = rigid_depth[0]
            soft_depth = soft.geometry(state, com, jacobian=False)[-1][0]
            rigid_overlap = (rigid_depth - rigid.physical_margin).clamp_min(0.)
            soft_overlap = (soft_depth - soft.shape_margin).clamp_min(0.)
            rigid_payload = (rigid.owners == count + rigid_id).any(-1)
            soft_owner = soft.ports.owners[:, 0]
            soft_active = contacts.soft_material.stiffness > 0.
            if soft.mesh_force_filter is not None:
                soft_active &= soft.mesh_force_filter(state, com)[0]
            rigid_active = rigid_payload & (rigid.material > 0.)
            rigid_jaws = [rigid_active & (rigid.owners == count + jaw).any(-1) for jaw in jaws[0]]
            soft_jaws = [soft_active & (soft_owner == count + jaw) for jaw in jaws[1]]
            pairs = ((rigid_overlap, rigid_jaws[0] | rigid_jaws[1]),
                     (rigid_overlap, rigid_active & (rigid.owners == oracle.scene.world).any(-1)),
                     (soft_overlap, soft_jaws[0] | soft_jaws[1]),
                     (soft_overlap, soft_active & (soft_owner == oracle.scene.world)))
            for name, (overlap, mask) in zip(peaks, pairs, strict=True):
                if bool(mask.any()):
                    maximum = float(overlap[mask].max())
                    if maximum > peaks[name]:
                        peaks[name] = maximum
                        peak_times[name] = float(time)
            in_window = witness_window is not None and witness_window[0] - 1e-9 <= time <= witness_window[1] + 1e-9
            if holding or in_window:
                witness = dict(time_s=float(time),
                    rigid_jaw_nearest_gap_m=[-float(rigid_depth[mask].max()) if bool(mask.any()) else None
                                             for mask in rigid_jaws],
                    soft_jaw_nearest_gap_m=[-float(soft_depth[mask].max()) if bool(mask.any()) else None
                                            for mask in soft_jaws])
                if in_window:
                    support = rigid_active & (rigid.owners == oracle.scene.world).any(-1)
                    jaw_rows = []
                    for mask in rigid_jaws:
                        rows = torch.where(mask)[0]
                        if not len(rows):
                            jaw_rows.append(None)
                            continue
                        row = rows[rigid_depth[rows].argmax()]
                        shape_ids = rigid.shapes[row].tolist()
                        jaw_rows.append(dict(shape_ids=shape_ids,
                                             shape_labels=[model.shape_label[index] for index in shape_ids],
                                             normal=rigid.normal[row].tolist(),
                                             surface_points_m=rigid_surface[0, row].tolist(),
                                             physical_overlap_m=float(rigid_overlap[row])))
                    witness.update(rigid_support_nearest_gap_m=float(-rigid_depth[support].max()) if bool(support.any()) else None,
                                   rigid_payload_position_m=pose[rigid_id, :3].tolist(),
                                   rigid_payload_orientation=pose[rigid_id, 3:].tolist(),
                                   deepest_rigid_jaw_rows=jaw_rows)
                    window_witnesses.append(witness)
            if holding:
                bilateral['rigid'] += all(bool((rigid_depth[mask] > 0.).any()) for mask in rigid_jaws)
                bilateral['soft'] += all(bool((soft_depth[mask] > 0.).any()) for mask in soft_jaws)
                physical_bilateral['rigid'] += all(bool((rigid_overlap[mask] > 0.).any()) for mask in rigid_jaws)
                physical_bilateral['soft'] += all(bool((soft_overlap[mask] > 0.).any()) for mask in soft_jaws)
                hold_witnesses.append(witness)
    result = dict(saved_states=len(x), hold_states=int(hold.sum()), hold_bilateral_samples=bilateral,
                hold_bilateral_physical_samples=physical_bilateral,
                terminal_rigid_lift_m=float(body[-1, rigid_id, 2] - body[0, rigid_id, 2]),
                terminal_soft_lift_m=float(soft_com[-1, 2] - soft_com[0, 2]),
                hold_rigid_relative_excursion_m=relative[0], hold_soft_relative_excursion_m=relative[1],
                hold_tangent_excursion_m=dict(rigid=tangent_excursion[0], soft=tangent_excursion[1]),
                vertical_carrier_motion=carriers,
                hold_normal_excursion_m=dict(rigid=normal_excursion[0], soft=normal_excursion[1]),
                hold_rigid_maximum_relative_turn_deg=float(np.rad2deg(largest_turn)),
                minimum_tet_ratio=float(volume.min()), maximum_principal_stretch=float(stretches.max()),
                deformation_by_phase=deformation_by_phase,
                minimum_payload_volume_ratio=float(total_volume_ratio.min()),
                minimum_hold_payload_volume_ratio=float(total_volume_ratio[hold].min()),
                terminal_payload_volume_ratio=float(total_volume_ratio[-1]),
                sampled_witness_overlap_m=peaks, sampled_witness_peak_times_s=peak_times,
                hold_witnesses=hold_witnesses)
    if energy is not None:
        result['material_energy'] = energy_peaks(energy, energy_times)
    if run['objects'] in ('cylinder_ball', 'cylinder_block'):
        axis = Rotation.from_quat(body[:, rigid_id, 3:]).apply([0., 0., 1.])
        tilt = np.rad2deg(np.arccos(np.clip(np.abs(axis[:, 2]), 0., 1.)))
        result['maximum_hold_cylinder_axis_tilt_deg'] = float(tilt[hold].max())
        result['terminal_cylinder_axis_tilt_deg'] = float(tilt[-1])
    if witness_window is not None:
        result['additional_witness_window_s'] = witness_window
        result['additional_witnesses'] = window_witnesses
    return result


def grasp_deltas(candidate, reference):
    changes = dict(
        lift_delta_m={kind: candidate[f'terminal_{kind}_lift_m'] - reference[f'terminal_{kind}_lift_m']
                      for kind in ('rigid', 'soft')},
        slip_delta_m={kind: candidate['hold_tangent_excursion_m'][kind] - reference['hold_tangent_excursion_m'][kind]
                      for kind in ('rigid', 'soft')},
        overlap_delta_m={kind: value - reference['sampled_witness_overlap_m'][kind]
                         for kind, value in candidate['sampled_witness_overlap_m'].items()},
        minimum_tet_ratio_delta=candidate['minimum_tet_ratio'] - reference['minimum_tet_ratio'],
        peak_principal_stretch_delta=candidate['maximum_principal_stretch'] - reference['maximum_principal_stretch'])
    for key in ('maximum_hold_cylinder_axis_tilt_deg', 'terminal_cylinder_axis_tilt_deg'):
        if key in candidate and key in reference:
            changes[key + '_delta'] = candidate[key] - reference[key]
    candidate_contacts = candidate.get('hold_bilateral_physical_samples')
    reference_contacts = reference.get('hold_bilateral_physical_samples')
    if (candidate.get('hold_states') == reference.get('hold_states')
            and candidate_contacts is not None and reference_contacts is not None):
        changes['bilateral_hold_delta'] = {kind: candidate_contacts[kind] - reference_contacts[kind]
                                          for kind in ('rigid', 'soft')}
    measured = candidate.get('material_energy', {})
    baseline = reference.get('material_energy', {})
    if measured.get('finite') and baseline.get('finite'):
        keys = ('peak_kinetic_j', 'peak_elastic_change_j', 'peak_mechanical_relative_potential_j',
                'peak_deviatoric_elastic_change_j', 'peak_volumetric_elastic_change_j')
        changes['material_energy'] = {key: measured[key] - baseline[key] for key in keys}
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--qualify-hold', action='store_true', help='Require the authored lift, retraction and bilateral hold')
    parser.add_argument('--allow-analytic-ablation', action='store_true',
                        help='Audit a matched residual rollout with zero network calls')
    parser.add_argument('--witness-window', nargs=2, metavar=('BEGIN', 'END'), type=float,
                        help='Report additional contact witness samples in these authored seconds')
    args = parser.parse_args()
    if args.witness_window and (not np.isfinite(args.witness_window).all()
                                or not 0. <= args.witness_window[0] <= args.witness_window[1]):
        parser.error('Finite nonnegative witness times in order are required')
    from wp_vbd.newton_source import activate_newton_source, newton_revision

    activate_newton_source()
    import newton
    import torch
    import warp as wp
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.w1_dual_grasp_scene import assess_recording, build

    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    runs = [json.loads((folder / 'run.json').read_text()) for folder in (args.recording, args.reference)]
    candidate, reference = runs
    analytical = (args.allow_analytic_ablation and candidate['mode'] == 'analytic_residual_ablation'
                  and candidate.get('nn_backbone_calls') == 0)
    if ((candidate['mode'] != 'shared_network_inference' and not analytical) or candidate['teacher_trajectory_reads']
            or any(candidate['forbidden_solver_calls'].values()) or reference['mode'] != 'continuous_pure_vbd_teacher'
            or not reference['native_task_audit']['accepted'] or not candidate['full_authored_timeline_recorded']):
        raise ValueError('Compare a complete independent model rollout against an accepted native reference')
    options = reference['physical_parameters']
    if (any(candidate[key] != options[key] for key in ('style', 'objects', 'friction', 'release'))
            or candidate['soft_lame_lambda'] != options['soft_lambda']
            or any(candidate.get(key, default) != options.get(key, default)
                   for key, default in (('rigid_size_scale', 1.), ('soft_size_scale', [1., 1., 1.])))
            or any(run['newton_source']['revision'] != newton_revision() for run in runs)
            or any(hashlib.sha256(Path(run['asset']).read_bytes()).hexdigest() != reference['asset_sha256'] for run in runs)):
        raise ValueError('W1 assets, material and grasp setup must match')
    with TemporaryDirectory(prefix='wp-w1-dual-audit-') as output:
        example = build(wp, newton, asset=reference['asset'], output=Path(output), device='cpu',
                        initialize_controls=False, **options)
        scene = export_model(example.model, reference['solver_configuration'], reference['scene'], newton,
                             reference['physical_dt'], 'cpu')
        scene.metadata['detection_motion_budget'] = .012
        oracle = SurfaceJointCollisionOracle(example.model, scene, wp, newton)
        with np.load(args.recording / 'trajectory.npz', allow_pickle=False) as tape:
            times = tape['physical_time']
            motor = tape['motor_target']
        with np.load(args.reference / 'trajectory.npz', allow_pickle=False) as tape:
            reference_index = np.rint(times / reference['physical_dt']).astype(int)
            if (not np.allclose(times, tape['physical_time'][reference_index], atol=1e-9, rtol=0)
                    or not np.array_equal(motor, tape['motor_target'][reference_index])):
                raise ValueError('The compared states must use the same observed times and motor targets')
        report = {
            'model': measure(args.recording, candidate, np.arange(len(times)), example, oracle, wp, args.witness_window),
            'reference': measure(args.reference, reference, reference_index, example, oracle, wp, args.witness_window),
            'candidate_mode': candidate['mode'],
            'scope': 'Saved poses only. Contact witnesses are recomputed without advancing dynamics. '
                     'Bilateral samples count both active finger witnesses and do not certify a feasible grasp wrench.',
            'material_energy_scope': 'Saved soft payload with common material, mass and gravity. '
                                     'Elastic and gravitational changes use the initial pose as reference. '
                                     'Robot work, rigid payload energy, contact energy and solver-only penalties are excluded.',
        }
    if args.qualify_hold:
        task = assess_recording(args.recording, candidate)
        model = report['model']
        bilateral = bool(model['hold_states'] and all(value == model['hold_states']
                                                      for value in model['hold_bilateral_samples'].values()))
        report['task_acceptance'] = task
        report['bilateral_loading_throughout_hold'] = bilateral
        finite_energy = all(report[side].get('material_energy', {}).get('finite', True)
                            for side in ('model', 'reference'))
        report['status'] = 'PASS' if task['accepted'] and bilateral and finite_energy else 'FAIL'
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if args.qualify_hold and report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
