"""Run the nine authored review scenes with one residual-optimizer checkpoint."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from train_residual_optimizer import ROOT, digest, write_json

ROBOT_SCENES = (
    ('01_franka_soft_block', 'franka', 'audit_franka_hold.py', '--recordings'),
    ('02_franka_cloth_corner', 'cloth', 'audit_franka_cloth_corner.py', '--recording'),
    ('03_piper_soft_on_rigid', 'piper', 'audit_piper_soft_place.py', '--recording'),
    ('04_w1_bag_packing', 'w1', 'verify_w1_bag_recording.py', '--recording'),
    ('05_w1_cylinder_soft_ball', 'w1_dual', 'audit_w1_dual_grasp.py', '--recording'),
    ('06_franka_rigid_on_cloth', 'franka_rigid_cloth', 'audit_rigid_cloth_place.py', '--recording'),
)
TWIST = '07_official_cloth_twist'
DOMINO = ('08_domino_spiral_nominal', '09_domino_spiral_low_friction')
SCENES = tuple(row[0] for row in ROBOT_SCENES) + (TWIST,) + DOMINO
BASELINE = ROOT / 'outputs/worldparticle_goal_continuation_20261202_230617/review_latest_candidates/current_reproducibility.json'
DOMINO_REFERENCE = {
    DOMINO[0]: ROOT / 'outputs/panel_flow_next/rigid_held_rollouts_v1/native/domino_spiral_authored.npz',
    DOMINO[1]: ROOT / 'outputs/panel_flow_next/rigid_support_learning_v1/native_lower_friction/domino_spiral_authored.npz',
}
BASELINE_METRICS = {
    '02_franka_cloth_corner': ('corner_lift_m', 'final_cloth_vertical_span_m', 'nonrigid_rms_peak_m',
                              'bilateral_corner_contact_fraction_during_hold', 'maximum_held_corner_tool_distance_m',
                              'maximum_principal_stretch', 'minimum_triangle_area_ratio',
                              'maximum_robot_cloth_surface_overlap_m', 'maximum_sampled_self_crossing_depth_m',
                              'final_severe_panel_hinges'),
    '03_piper_soft_on_rigid': ('whole_block_peak_minimum_surface_table_clearance_m', 'minimum_tet_volume_ratio',
                              'nonrigid_rms_peak_m', 'maximum_robot_soft_surface_overlap_m',
                              'maximum_cube_soft_surface_overlap_m', 'final_soft_surface_cube_top_gap_m',
                              'final_maximum_soft_vertex_speed_m_s'),
    '04_w1_bag_packing': ('surface_inside_final_interval_frames', 'left_bilateral_contact_fraction_after_grasp',
                          'minimum_robot_visual_table_clearance_m', 'last_interval_maximum_cube_speed_m_s'),
    '06_franka_rigid_on_cloth': ('payload_peak_lift_m', 'payload_x_travel_m', 'maximum_principal_stretch',
                               'minimum_triangle_area_ratio', 'minimum_payload_bottom_cloth_gap_m',
                               'final_hold_maximum_payload_speed_m_s'),
}
# Measure direction only where the physical interpretation is monotonic.
# Keep pose, lift, deformation and timing differences that require paired
# interpretation in the raw measurements.
BASELINE_DIRECTIONS = {
    '01_franka_soft_block': (
        ('minimum_tet_volume_ratio', 'higher'), ('maximum_robot_material_overlap_m', 'lower'),
        ('maximum_world_material_overlap_m', 'lower'), ('lift_maximum_com_excursion_relative_to_hand_m', 'lower'),
        ('hold_maximum_com_excursion_relative_to_hand_m', 'lower')),
    '02_franka_cloth_corner': (
        ('bilateral_corner_contact_fraction_during_hold', 'higher'), ('maximum_held_corner_tool_distance_m', 'lower'),
        ('maximum_robot_cloth_surface_overlap_m', 'lower'), ('maximum_sampled_self_crossing_depth_m', 'lower'),
        ('maximum_principal_stretch', 'lower'), ('minimum_triangle_area_ratio', 'higher'),
        ('final_severe_panel_hinges', 'lower'), ('material_energy.peak_elastic_change_j', 'lower'),
        ('material_energy.peak_mechanical_relative_initial_potential_j', 'lower')),
    '03_piper_soft_on_rigid': (
        ('minimum_tet_volume_ratio', 'higher'), ('maximum_robot_soft_surface_overlap_m', 'lower'),
        ('maximum_cube_soft_surface_overlap_m', 'lower'), ('final_maximum_soft_vertex_speed_m_s', 'lower')),
    '04_w1_bag_packing': (
        ('surface_inside_final_interval_frames', 'higher'),
        ('left_finger_geometry.bilateral_physical_witness_fraction', 'higher'),
        ('left_finger_geometry.maximum_left_jaw_paper_overlap_m', 'lower'),
        ('payload_table_backed_paper_geometry.loaded_frames', 'higher'),
        ('paper_table_clearance.maximum_penetration_m', 'lower'),
        ('last_interval_maximum_cube_speed_m_s', 'lower')),
    '05_w1_cylinder_soft_ball': (
        ('bilateral_hold_delta.rigid', 'higher'), ('bilateral_hold_delta.soft', 'higher'),
        ('slip_delta_m.rigid', 'lower'), ('slip_delta_m.soft', 'lower'),
        ('overlap_delta_m.rigid_jaw', 'lower'), ('overlap_delta_m.soft_jaw', 'lower'),
        ('overlap_delta_m.rigid_support', 'lower'), ('overlap_delta_m.soft_support', 'lower'),
        ('minimum_tet_ratio_delta', 'higher'), ('peak_principal_stretch_delta', 'lower')),
    '06_franka_rigid_on_cloth': (
        ('carried_grasp.bilateral_contact_samples', 'higher'), ('carried_grasp.tangential_slip_m', 'lower'),
        ('carried_grasp.maximum_jaw_payload_overlap_m', 'lower'), ('final_hold_maximum_payload_speed_m_s', 'lower'),
        ('maximum_principal_stretch', 'lower'), ('minimum_triangle_area_ratio', 'higher')),
    TWIST: (('maximum_sampled_self_crossing_depth_m', 'lower'), ('minimum_triangle_area_ratio', 'higher'),
            ('maximum_principal_stretch', 'lower')),
    **dict.fromkeys(DOMINO, (
        ('maximum_physical_overlap_m', 'lower'), ('contiguous_toppled', 'higher'),
        ('trajectory_position_rms_m', 'lower'), ('toppling_timing.rms_error_seconds', 'lower'))),
}


def match_robot_options(name, options, comparison):
    reference = json.loads(comparison.read_text())
    physical = reference.get('physical_parameters', {})
    switch = []
    if name == '01_franka_soft_block':
        controls = {key: physical[key] for key in ('arm_drive_ke', 'joint_linear_ke', 'joint_angular_ke',
                                                  'grasp_x', 'grasp_yaw', 'grasp_height', 'grip_open', 'grip_closed', 'block_size_m')}
        controls['material_mu'], controls['material_lambda'] = physical['tet_material'][:2]
        controls['friction'] = physical.get('friction_override')
    elif name == '03_piper_soft_on_rigid':
        controls = {key: physical[key] for key in ('material_mu', 'material_lambda', 'friction')}
    elif name == '04_w1_bag_packing':
        controls = {key: reference[key] for key in ('bag_profile', 'bag_grip', 'friction')}
        material = reference.get('bag_material')
        if material is not None:
            controls['bag_material'] = [material[key] for key in ('membrane', 'membrane_damping', 'bend', 'bend_damping',
                                                                  'rim_bend', 'rim_damping', 'crease_bend', 'crease_damping')]
        switch = [key for key in ('track_bag_rim_during_grasp', 'track_bag_mouth_for_release') if reference.get(key)]
    elif name == '05_w1_cylinder_soft_ball':
        controls = {key: reference[key] for key in ('style', 'objects', 'friction')}
        controls['rigid_size_scale'] = reference.get('rigid_size_scale', 1.)
        controls['soft_size_scale'] = reference.get('soft_size_scale', [1., 1., 1.])
        controls['soft_lambda'] = reference.get('soft_lame_lambda')
        switch = ['release'] if reference.get('release') else []
    elif name == '06_franka_rigid_on_cloth':
        controls = {key: physical[key] for key in ('payload_size_m', 'payload_density_kg_m3') if key in physical}
        controls['friction'] = physical.get('friction_override')
        if physical.get('cloth_material') is not None:
            controls['cloth_material'] = [physical['cloth_material'][key] for key in ('tri_ke', 'tri_ka', 'tri_kd', 'edge_ke', 'edge_kd')]
        controls['place_height'] = physical.get('place_height_m')
    else:
        return None
    for key, value in controls.items():
        values = value if isinstance(value, (tuple, list)) else (value,)
        flag = '--' + key.replace('_', '-')
        if flag in options:
            index = options.index(flag)
            del options[index:index + len(values) + 1]
        if value is not None:
            options.extend((flag, *(str(item) for item in values)))
    options.extend('--' + key.replace('_', '-') for key in switch if '--' + key.replace('_', '-') not in options)
    return controls | dict.fromkeys(switch, True)


def scalar_deltas(candidate, baseline, fields):
    return {key: candidate[key] - baseline[key] for key in fields
            if isinstance(candidate.get(key), (int, float)) and isinstance(baseline.get(key), (int, float))}


def archive_deltas(name, candidate, baseline):
    if name == '05_w1_cylinder_soft_ball':
        from audit_w1_dual_grasp import grasp_deltas
        return grasp_deltas(candidate['model'], baseline['model'])
    changes = scalar_deltas(candidate, baseline, BASELINE_METRICS[name])
    if name == '02_franka_cloth_corner':
        measured = candidate.get('sampled_material_energy', {}).get('recording') or {}
        archived = baseline.get('sampled_material_energy', {}).get('recording') or {}
        energy = scalar_deltas(measured, archived, ('peak_kinetic_j', 'peak_elastic_change_j',
                                                    'peak_mechanical_relative_initial_potential_j'))
        if energy:
            changes['material_energy'] = energy
    if name == '03_piper_soft_on_rigid':
        previous = baseline.get('deformation_by_phase', {})
        fields = ('minimum_tet_volume_ratio', 'peak_nonrigid_rms_m', 'bilateral_physical_samples',
                  'maximum_cube_soft_surface_overlap_m',
                  'maximum_loaded_com_excursion_relative_to_wrist_m')
        phases = {phase: scalar_deltas(values, previous[phase], fields)
                  for phase, values in candidate.get('deformation_by_phase', {}).items() if phase in previous}
        if phases:
            changes['deformation_by_phase'] = phases
        energy = scalar_deltas(candidate.get('material_energy', {}), baseline.get('material_energy', {}),
                               ('peak_kinetic_j', 'peak_elastic_change_j', 'peak_mechanical_relative_potential_j'))
        if energy:
            changes['material_energy'] = energy
    if name == '06_franka_rigid_on_cloth':
        grasp = scalar_deltas(candidate.get('carried_grasp') or {}, baseline.get('carried_grasp') or {},
                              ('bilateral_contact_samples', 'tangential_slip_m', 'normal_motion_m',
                               'relative_rotation_deg', 'maximum_jaw_payload_overlap_m'))
        if grasp:
            changes['carried_grasp'] = grasp
    if name != '04_w1_bag_packing':
        return changes
    for field, keys in (
        ('paper_shape', ('final_nonrigid_rms_m', 'peak_nonrigid_rms_m')),
        ('paper_table_clearance', ('maximum_penetration_m', 'frames_below_table')),
        ('left_finger_geometry', ('bilateral_physical_witness_fraction', 'maximum_left_jaw_paper_overlap_m')),
    ):
        delta = scalar_deltas(candidate.get(field, {}), baseline.get(field, {}), keys)
        if delta:
            changes[field] = delta
    actual = candidate.get('left_finger_geometry', {})
    archived = baseline.get('left_finger_geometry', {})
    for field, keys in (
        ('payload_table_backed_paper_geometry', ('loaded_frames', 'frames_with_other_upward_load', 'maximum_compression_m')),
        ('payload_release_motion', ('first_paper_contact_s', 'first_side_paper_contact_s',
                                    'first_upward_paper_contact_s', 'peak_horizontal_speed_m_s')),
        ('paper_material_energy', ('peak_kinetic_j', 'peak_elastic_change_j', 'final_elastic_change_j',
                                   'peak_membrane_change_j', 'peak_bending_change_j',
                                   'peak_mechanical_relative_initial_potential_j')),
    ):
        delta = scalar_deltas(actual.get(field, {}), archived.get(field, {}), keys)
        if delta:
            changes[field] = delta
    release_samples = candidate.get('release_geometry_samples', [])
    baseline_samples = baseline.get('release_geometry_samples', [])
    shared_samples = []
    for reference in baseline_samples:
        matching = [sample for sample in release_samples
                    if math.isclose(sample['time_s'], reference['time_s'], rel_tol=0., abs_tol=1e-8)]
        if len(matching) == 1:
            shared_samples.append((matching[0], reference))
    if baseline_samples and len(shared_samples) == len(baseline_samples):
        fields = ('bag_nonrigid_rms_m', 'mouth_height_span_m', 'payload_rim_horizontal_offset_m',
                  'payload_bottom_height_minus_floor_mean_m')
        changes['release_geometry_samples'] = [dict(time_s=sample['time_s'], **scalar_deltas(sample, reference, fields))
            for sample, reference in shared_samples]
    if 'tracked_paper_tangent_excursion_m' in actual and 'tracked_paper_tangent_excursion_m' in archived:
        if math.isclose(actual['tracked_paper_from_s'], archived['tracked_paper_from_s'], abs_tol=1e-8):
            changes['tracked_paper_tangent_excursion_m'] = [
                left - right for left, right in zip(actual['tracked_paper_tangent_excursion_m'],
                                                    archived['tracked_paper_tangent_excursion_m'], strict=True)]
    right_grasp = scalar_deltas(actual.get('right_payload_geometry', {}), archived.get('right_payload_geometry', {}),
                                ('maximum_right_jaw_cube_overlap_m', 'last_bilateral_physical_witness_s'))
    if right_grasp:
        changes['right_payload_geometry'] = right_grasp
    return changes


def embedded_baseline_review(name, audit, quality, archive, twist_reference):
    if name == '01_franka_soft_block' and 'baseline_comparison' in audit:
        return dict(report=str(quality), source=str(archive), **audit['baseline_comparison'])
    if name == TWIST:
        changes = scalar_deltas(audit['model_material'], audit['reference_material'],
                                ('minimum_principal_stretch', 'maximum_principal_stretch', 'minimum_triangle_area_ratio'))
        changes['maximum_sampled_self_crossing_depth_m'] = (audit['maximum_sampled_self_crossing_depth_m']
                                                          - max(sample['reference_depth_m'] for sample in audit['samples']))
        reference = dict(report=str(quality), source=str(twist_reference), status='MATCHED_NATIVE',
                         candidate_minus_baseline=changes)
        if archive is not None:
            recorded = json.loads(archive.read_text())
            reference['archive_coverage'] = dict(recording=str(archive), frames=recorded.get('frames'),
                                                  particles=recorded.get('particle_count'),
                                                  original_asset=recorded.get('preview_asset') is None)
        return reference
    if name in DOMINO and len(audit['runs']) == 2:
        candidate, baseline = audit['runs']
        reference = dict(report=str(quality), source=baseline['recording'])
        if not math.isclose(candidate['common_physical_seconds'], baseline['common_physical_seconds'],
                            rel_tol=0., abs_tol=1e-8):
            return dict(reference, status='DIFFERENT_RECORDED_HORIZONS')
        changes = scalar_deltas(candidate, baseline, ('maximum_physical_overlap_m', 'trajectory_position_rms_m',
                                                      'terminal_position_rms_m', 'terminal_orientation_rms_degrees'))
        changes.update(scalar_deltas(candidate['model'], baseline['model'], ('toppled', 'contiguous_toppled')))
        changes['toppling_timing'] = scalar_deltas(candidate['toppling_timing'], baseline['toppling_timing'],
                                                  ('rms_error_seconds', 'max_absolute_error_seconds', 'last_body_lag_seconds'))
        return dict(reference, status='MATCHED_HORIZON', candidate_minus_baseline=changes)
    return None


def baseline_directions(name, comparison):
    deltas = (comparison or {}).get('candidate_minus_baseline', {})
    measurements = {}
    for field, preferred in BASELINE_DIRECTIONS[name]:
        value = deltas
        for key in field.split('.'):
            value = value.get(key) if isinstance(value, dict) else None
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            measurements[field] = {'direction': 'unmeasured'}
            continue
        preferred_delta = value if preferred == 'higher' else -value
        direction = 'improvement' if preferred_delta > 0 else 'regression' if preferred_delta < 0 else 'unchanged'
        measurements[field] = {'direction': direction, 'candidate_minus_baseline': value}
    return measurements


def measured_frame_rate(record, frames, *, live=False):
    timing = record.get('frame_timing', {})
    elapsed = timing.get('live_render_seconds' if live else 'frame_work_seconds')
    device = timing.get('device', '')
    synchronization = 'cuda_device_at_frame_completion' if device.startswith('cuda:') else 'cpu'
    if (not frames or timing.get('frames_timed') != frames or timing.get('synchronization') != synchronization
            or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0
            or (timing.get('live_render_seconds') is not None) != live
            or timing.get('headless_native_reference_fps') is not None):
        return None
    return {'fps': frames / elapsed, 'frames': frames, 'seconds': elapsed, 'device': device,
            'synchronization': synchronization}


def paired_recording_equal(name, headless, live):
    import numpy as np

    if name == TWIST:
        files = ('particle_position.npy', 'final_particle_velocity.npy')
        return all(np.array_equal(np.load(headless.parent / path, mmap_mode='r', allow_pickle=False),
                                  np.load(live.parent / path, mmap_mode='r', allow_pickle=False)) for path in files)
    headless_data = headless.with_suffix('.npz') if name in DOMINO else headless.parent / 'trajectory.npz'
    live_data = live.with_suffix('.npz') if name in DOMINO else live.parent / 'trajectory.npz'
    with np.load(headless_data, allow_pickle=False) as recorded, np.load(live_data, allow_pickle=False) as rendered:
        required = {'x', 'q', 'v', 'omega'} if name in DOMINO else {'particle_position', 'body_pose', 'physical_time'}
        return required <= set(recorded.files) == set(rendered.files) and all(
            np.array_equal(recorded[key], rendered[key]) for key in recorded.files)


def write_review(output, result):
    def artifact(path, label):
        return f'[{label}]({os.path.relpath(path, output)})' if path else '—'

    lines = [
        '# WorldParticle 九场回放', '',
        f'共享检查点 SHA-256 `{result["checkpoint_sha256"]}`，训练步编号 {result["checkpoint_step"]}。', '',
        f'已录完整场景 {result["recorded_cases"]}/{len(result["cases"])}，任务检查通过 {result["quality_passed_cases"]} 场。', '',
        '| 场景 | 回放帧数 | 任务检查 | GPU 端到端 FPS | 实时窗口 FPS | 录像 | 场景审计 | 基线指标 | 归档录像 |',
        '| --- | ---: | --- | ---: | ---: | --- | --- | --- | --- |',
    ]
    for name, case in result['cases'].items():
        passed = case.get('quality_passed')
        status = '通过' if passed is True else '未通过' if passed is False else '待验收'
        if 'contiguous_toppled' in case:
            status += f'，连续倾倒 {case["contiguous_toppled"]} 块'
        comparison = case.get('baseline_measurements', {})
        directions = baseline_directions(name, comparison)
        unfavorable = sum(value['direction'] == 'regression' for value in directions.values())
        measured = sum(value['direction'] != 'unmeasured' for value in directions.values())
        baseline_status = f'{unfavorable} 项不利变化，已测 {measured}/{len(directions)}' if measured else '待测'
        baseline_report = artifact(comparison.get('report'), '测量')
        video = artifact(case.get('video'), '录像') if case.get('video') else artifact(case.get('partial_video'), '未完成片段')
        performance = case.get('performance', {})
        gpu = performance.get('headless') or {}
        window = performance.get('window') or {}
        gpu_fps = f'{gpu["fps"]:.2f}' if gpu.get('device', '').startswith('cuda:') else '—'
        live_fps = f'{window["fps"]:.2f}' if 'fps' in window else '—'
        if window and not window['bitwise_trajectory_match']:
            live_fps += '（轨迹有差异）'
        lines.append(f'| {name} | {case["frames"]}/{case["authored_frames"]} | {status} | '
                     f'{gpu_fps} | {live_fps} | {video} | {artifact(case.get("quality_report"), "报告")} | '
                     f'{baseline_status} {baseline_report} | '
                     f'{artifact(case.get("baseline_video"), "基线")} |')
    if active := result.get('active_grasp_holdouts'):
        status = '通过' if active['exit_code'] == 0 else '需检查'
        lines.extend(('', f'同一权重的独立抓取验收{status}。{artifact(active["report"], "留出抓取报告")}'))
    lines.extend(('', 'GPU 端到端帧率计入物理和帧末设备同步。实时窗口独立测量，逐帧校对同配置录制。', '',
                  '基线栏统计有明确好坏方向的测量差值。差值大小、缺测项目及需结合录像判断的指标见 [基线对照](baseline_comparison.json)。', '',
                  '逐项物理参数、来源、命令和原始结果见 [复跑记录](manifest.json)。', ''))
    target = output / 'README.md'
    temporary = target.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines))
    temporary.replace(target)


def main():
    from wp_vbd.inference_policy import POLICIES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0', choices=('cpu', 'cuda:0'))
    parser.add_argument('--execution-policy', choices=POLICIES, default='reference',
                        help='Use the same inference execution policy for every demo in this run')
    parser.add_argument('--cases', nargs='+', choices=SCENES, default=SCENES)
    parser.add_argument('--recipe', type=Path, default=ROOT / 'configs/robot_validation_panel_flow.json')
    parser.add_argument('--baseline-manifest', type=Path, default=BASELINE)
    parser.add_argument('--block-substeps', type=int, help='Use more physical substeps per authored Franka soft block frame')
    parser.add_argument('--block-residual-iterations', type=int,
                        help='Set the residual optimizer iteration budget for the Franka soft block')
    parser.add_argument('--block-refine-compression', action='store_true',
                        help='Use smaller physics steps while the Franka soft block is compressed')
    parser.add_argument('--block-tet-volume-barrier', type=float)
    parser.add_argument('--block-tet-volume-barrier-at-floor', action='store_true')
    parser.add_argument('--block-tet-distortion-activation', type=float)
    parser.add_argument('--block-tet-expansion-activation', type=float)
    parser.add_argument('--block-jaw-overlap-onset-m', type=float)
    parser.add_argument('--block-residual-fixed-friction-potential', action='store_true')
    parser.add_argument('--piper-tet-volume-barrier', type=float)
    parser.add_argument('--piper-tet-volume-barrier-at-floor', action='store_true')
    parser.add_argument('--piper-tet-volume-floor', type=float)
    parser.add_argument('--piper-tet-volume-path-limiter', action='store_true')
    parser.add_argument('--piper-support-overlap-onset-m', type=float)
    parser.add_argument('--piper-support-overlap-gain', type=float)
    parser.add_argument('--piper-settle-substeps', type=int)
    parser.add_argument('--piper-settle-during-withdrawal', action='store_true')
    parser.add_argument('--piper-tet-distortion-activation', type=float)
    parser.add_argument('--block-tet-volume-floor', type=float)
    parser.add_argument('--block-tet-volume-path-limiter', action='store_true')
    parser.add_argument('--block-tet-volume-margin-recovery', action='store_true')
    parser.add_argument('--block-residual-constraint-coarse', action='store_true')
    parser.add_argument('--corner-reference', type=Path, default=ROOT / 'outputs/cloth_grasp_v56/native_standalone')
    parser.add_argument('--corner-substeps', type=int, help='Use more physical substeps per authored Franka cloth frame')
    parser.add_argument('--dual-substeps', type=int, help='Use more physical substeps per authored W1 dual-grasp frame')
    parser.add_argument('--dual-persistent-rigid-friction', action=argparse.BooleanOptionalAction, default=None,
                        help='Carry accepted rigid friction for the W1 dual-grasp demo and active holdouts')
    parser.add_argument('--rigid-cloth-substeps', type=int, help='Use more physical substeps per authored rigid-on-cloth frame')
    parser.add_argument('--bag-substeps', type=int, help='Use this many physical substeps per W1 bag frame')
    parser.add_argument('--rigid-cloth-persistent-rigid-friction', action='store_true')
    parser.add_argument('--rigid-cloth-fixed-friction-potential', action='store_true')
    parser.add_argument('--corner-residual-constraint-coarse', action='store_true')
    parser.add_argument('--corner-rigid-curvature', action=argparse.BooleanOptionalAction, default=None,
                        help='Override the rotational contact curvature for Franka cloth corner')
    parser.add_argument('--coupled-constraint-scenes', nargs='+', choices=tuple(row[0] for row in ROBOT_SCENES), default=())
    parser.add_argument('--bag-complete-constraint-tree', action='store_true',
                        help='Use the coupled residual correction over the whole W1 bag joint tree')
    parser.add_argument('--bag-residual-fixed-friction-potential', action='store_true')
    parser.add_argument('--bag-no-elastic-shape-response', action='store_true',
                        help='Use the shared proposal without the optional analytic cloth shape directions')
    parser.add_argument('--bag-free-soft-tangent-support-scale', type=float,
                        help='Set numerical tangent support for free payload contacts without changing Coulomb friction')
    parser.add_argument('--bag-static-soft-tangent-support-scale', type=float,
                        help='Set numerical tangent support for paper contacts with static surfaces')
    parser.add_argument('--twist-reference', type=Path, default=ROOT / '.local/full_demo_20261119/twist_full11s.npz')
    parser.add_argument('--twist-adaptive-substeps', type=int, choices=range(3, 21), metavar='MAXIMUM')
    parser.add_argument('--twist-residual-iterations', type=int)
    parser.add_argument('--twist-minimum-adaptive-substeps', type=int, choices=range(1, 21), default=3)
    parser.add_argument('--twist-admission-maximum-stretch', type=float)
    parser.add_argument('--twist-admission-minimum-area', type=float)
    parser.add_argument('--twist-admission-crossing-depth-m', type=float)
    parser.add_argument('--twist-residual-crossing-recovery', action='store_true')
    parser.add_argument('--twist-residual-self-path-transport-recovery', action='store_true')
    parser.add_argument('--twist-residual-coupled-shell-recovery', action='store_true')
    parser.add_argument('--twist-residual-shell-boundary-carrier', action='store_true')
    parser.add_argument('--twist-boundary-transition-rings', type=int, choices=range(1, 7))
    parser.add_argument('--twist-path-subdivision-depth', type=int, choices=range(9), default=0)
    parser.add_argument('--domino-substeps', type=int, default=5)
    parser.add_argument('--domino-contact-phase-damping', action='store_true',
                        help='Apply rigid damping only after a domino contact enters its active layer')
    parser.add_argument('--domino-rigid-overlap-onset-m', type=float,
                        help='Add a normal penalty above this measured overlap')
    parser.add_argument('--dual-reference', type=Path,
                        default=ROOT / 'outputs/worldparticle_goal_continuation_20261202_230617/w1_dual_native_reference_480hz')
    parser.add_argument('--active-grasp-holdouts-manifest', type=Path,
                        help='Audit additional unseen W1 active grasps with the same checkpoint')
    parser.add_argument('--frames', type=int, help='Record only a short entry-point check')
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--measure-live-fps', action='store_true',
                        help='Repeat matching inference in a Newton window and audit the paired frame timing')
    parser.add_argument('--resume', action='store_true', help='Reuse complete cases and recover interrupted recordings')
    a = parser.parse_args()
    if a.frames is not None and a.frames < 1:
        parser.error('At least one frame is required')
    if a.corner_substeps is not None and a.corner_substeps < 1:
        parser.error('At least one Franka cloth substep is required')
    if a.block_substeps is not None and a.block_substeps < 1:
        parser.error('At least one Franka soft block substep is required')
    if a.block_residual_iterations is not None and a.block_residual_iterations < 2:
        parser.error('At least two shared iterations are required')
    if a.block_tet_expansion_activation is not None and not 1. < a.block_tet_expansion_activation < math.inf:
        parser.error('The block expansion activation must be finite and above one')
    if a.piper_tet_volume_barrier_at_floor and (a.piper_tet_volume_floor is None or a.piper_tet_volume_barrier is None
                                               or a.piper_tet_volume_floor >= a.piper_tet_volume_barrier):
        parser.error('The Piper floor-relative barrier requires explicit values with floor < activation')
    if a.piper_tet_volume_path_limiter and a.piper_tet_volume_floor is None:
        parser.error('The Piper volume path limiter requires a tetrahedral volume floor')
    if a.block_tet_volume_path_limiter and a.block_tet_volume_floor is None:
        parser.error('The block volume path limiter requires --block-tet-volume-floor')
    if a.block_tet_volume_barrier_at_floor and (a.block_tet_volume_floor is None or a.block_tet_volume_barrier is None
                                               or a.block_tet_volume_floor >= a.block_tet_volume_barrier):
        parser.error('The block floor-relative barrier requires explicit volume floor and activation with floor < activation')
    if a.block_tet_volume_margin_recovery and not a.block_tet_volume_path_limiter:
        parser.error('Block volume margin recovery requires --block-tet-volume-path-limiter')
    if a.block_jaw_overlap_onset_m is not None and not 0. < a.block_jaw_overlap_onset_m < math.inf:
        parser.error('The block jaw overlap onset must be a positive finite distance')
    if a.rigid_cloth_substeps is not None and a.rigid_cloth_substeps < 1:
        parser.error('At least one rigid-on-cloth substep is required')
    if a.bag_substeps is not None and a.bag_substeps < 1:
        parser.error('At least one W1 bag substep is required')
    for value in (a.bag_static_soft_tangent_support_scale, a.bag_free_soft_tangent_support_scale):
        if value is not None and not 0. < value < math.inf:
            parser.error('W1 bag tangent support scales must be positive and finite')
    if a.dual_substeps is not None and a.dual_substeps < 1:
        parser.error('At least one W1 dual-grasp substep is required')
    if a.domino_substeps < 1:
        parser.error('At least one Domino substep is required')
    if a.twist_adaptive_substeps is None and a.twist_minimum_adaptive_substeps != 3:
        parser.error('Specify an adaptive Cloth Twist limit to change its minimum substeps')
    if a.twist_residual_iterations is not None and a.twist_residual_iterations < 2:
        parser.error('At least two Cloth Twist residual iterations are required')
    if a.twist_adaptive_substeps is not None and a.twist_minimum_adaptive_substeps > a.twist_adaptive_substeps:
        parser.error('Cloth Twist minimum substeps must not exceed its adaptive limit')
    if a.twist_admission_maximum_stretch is not None and (
            not math.isfinite(a.twist_admission_maximum_stretch) or a.twist_admission_maximum_stretch <= 1.):
        parser.error('The Cloth Twist stretch limit must be finite and greater than one')
    if a.twist_admission_minimum_area is not None and not 0. < a.twist_admission_minimum_area <= 1.:
        parser.error('The Cloth Twist minimum area ratio must be in (0, 1]')
    if a.twist_admission_crossing_depth_m is not None and (
            not math.isfinite(a.twist_admission_crossing_depth_m) or a.twist_admission_crossing_depth_m < 0.):
        parser.error('A finite nonnegative Cloth Twist crossing depth is required')
    if a.twist_residual_crossing_recovery and a.twist_admission_crossing_depth_m is None:
        parser.error('Cloth Twist residual crossing recovery requires a crossing depth')
    if a.twist_residual_self_path_transport_recovery and not a.twist_residual_crossing_recovery:
        parser.error('Cloth Twist path transport recovery requires crossing recovery')
    if a.twist_residual_coupled_shell_recovery and not (a.twist_residual_crossing_recovery and (
            a.twist_admission_maximum_stretch is not None or a.twist_admission_minimum_area is not None)):
        parser.error('Cloth Twist coupled shell recovery requires crossing recovery and a material endpoint bound')

    import torch
    checkpoint = a.checkpoint.resolve(strict=True)
    weights = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if not weights['model_config'].get('residual_optimizer'):
        raise ValueError('Select a shared residual-optimizer checkpoint')
    recipe = json.loads(a.recipe.read_text())
    baseline = json.loads(a.baseline_manifest.read_text()) if a.baseline_manifest.is_file() else None
    newton = ROOT / recipe['newton_root']
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=newton, text=True).strip() != recipe['newton_sha']:
        raise ValueError('The demo recipe requires the pinned Newton revision')
    env = dict(os.environ, WP_VBD_NEWTON_ROOT=str(newton), PYGLET_HEADLESS='1', EGL_PLATFORM='surfaceless')
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', LP_NUM_THREADS='2',
                   MESA_LOADER_DRIVER_OVERRIDE='llvmpipe', __GLX_VENDOR_LIBRARY_NAME='mesa')
    window_env = {key: value for key, value in env.items() if key not in ('PYGLET_HEADLESS', 'EGL_PLATFORM')}
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=a.resume)
    lock = (output / 'review.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for subdir in ('recordings', 'videos', 'quality', 'logs'):
        (output / subdir).mkdir(exist_ok=a.resume)
    report_path = output / 'manifest.json'

    def recorded_option(value):
        if isinstance(value, Path):
            return str(value.resolve())
        return list(value) if isinstance(value, tuple) else value

    invocation = {key: recorded_option(value) for key, value in vars(a).items()
                  if key not in ('resume', 'measure_live_fps')}
    invocation['recipe_sha256'] = digest(a.recipe)
    invocation['baseline_manifest_sha256'] = digest(a.baseline_manifest) if baseline is not None else None
    if a.active_grasp_holdouts_manifest is not None:
        invocation['active_grasp_holdouts_manifest_sha256'] = digest(a.active_grasp_holdouts_manifest)

    result = dict(status='RUNNING', checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                  checkpoint_step=weights['step'], recipe=str(a.recipe.resolve()),
                  baseline_manifest=str(a.baseline_manifest.resolve()) if baseline is not None else None,
                  invocation=invocation, cases={})
    if a.resume and report_path.is_file():
        previous = json.loads(report_path.read_text())
        old_invocation = dict(previous.get('invocation') or {})
        for key in invocation.keys() & vars(a).keys() - old_invocation.keys():
            if invocation[key] == recorded_option(parser.get_default(key)):
                old_invocation[key] = invocation[key]
        if previous['checkpoint_sha256'] != result['checkpoint_sha256'] or old_invocation != invocation:
            raise ValueError('Review recovery requires identical input weights, scene options and sources')
        result['cases'] = previous['cases']

    def tool(script, *arguments):
        return [sys.executable, '-u', str(ROOT / 'scripts' / script), *(str(value) for value in arguments)]

    def run(name, stage, command, environment):
        case = result['cases'][name]
        case[stage] = {'command': command}
        write_json(report_path, result)
        with (output / 'logs' / f'{name}.{stage}.log').open('w') as log:
            code = subprocess.call(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        case[stage]['exit_code'] = code
        write_json(report_path, result)
        return code

    if a.active_grasp_holdouts_manifest is not None and a.frames is None:
        holdouts = output / 'active_grasp_holdouts'
        command = tool('audit_residual_active_grasps.py', '--checkpoint', checkpoint,
                       '--manifest', a.active_grasp_holdouts_manifest.resolve(), '--output', holdouts)
        if a.dual_persistent_rigid_friction is not None:
            command.append('--persistent-rigid-friction' if a.dual_persistent_rigid_friction else '--no-persistent-rigid-friction')
        with (output / 'logs' / 'active_grasp_holdouts.log').open('a') as log:
            code = subprocess.call(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        measured = holdouts / 'manifest.json'
        result['active_grasp_holdouts'] = dict(command=command, exit_code=code,
                                             report=str(measured) if measured.is_file() else None)
        write_json(report_path, result)

    robot = {row[0]: row[1:] for row in ROBOT_SCENES}
    for name in a.cases:
        recording = output / 'recordings' / name
        video = output / 'videos' / f'{name}.mp4'
        quality = output / 'quality' / f'{name}.json'
        trial = a.frames is not None
        shared = ['--checkpoint', checkpoint, '--device', a.device, '--execution-policy', a.execution_policy]
        case = result['cases'].setdefault(name, {})
        comparison = None
        if baseline is not None:
            source = baseline['scenes'][name.split('_', 1)[0]]
            baseline_recording = ROOT / source['gpu_recording']
            if baseline_recording.is_file() and digest(baseline_recording) == source['gpu_recording_sha256']:
                comparison = baseline_recording
                case['baseline_recording'] = str(comparison)
                case['baseline_recording_sha256'] = source['gpu_recording_sha256']
            baseline_video = ROOT / source['video']
            if baseline_video.is_file() and digest(baseline_video) == source['video_sha256']:
                case['baseline_video'] = str(baseline_video)
        if name in robot:
            scene, audit, audit_recording_argument = robot[name]
            entry = recipe['scenes'][scene]
            options = list(entry['arguments'])
            if '--execution-policy' in options:
                index = options.index('--execution-policy')
                del options[index:index + 2]
            expected_frames = int(options[options.index('--frames') + 1])
            if trial:
                options[options.index('--frames') + 1] = str(min(a.frames, expected_frames))
            # These switches are tied to the previous direct-response model.
            omit = {'--persistent-self-sides', '--local-self-contact-guard',
                    '--elastic-shape-response', '--analytic-elastic-shape-response'}
            options = [option for option in options if option not in omit]
            if comparison is not None:
                parameters = match_robot_options(name, options, comparison)
                if parameters is not None:
                    case['matched_physical_parameters'] = parameters
            if name == '01_franka_soft_block':
                if a.block_substeps is not None:
                    options[options.index('--substeps') + 1] = str(a.block_substeps)
                if a.block_residual_iterations is not None:
                    options.extend(('--residual-iterations', str(a.block_residual_iterations)))
                if a.block_refine_compression:
                    options.append('--refine-compression')
                if a.block_tet_volume_barrier is not None:
                    options.extend(('--tet-volume-barrier', str(a.block_tet_volume_barrier)))
                if a.block_tet_volume_barrier_at_floor:
                    options.append('--tet-volume-barrier-at-floor')
                if a.block_tet_distortion_activation is not None:
                    options.extend(('--tet-distortion-activation', str(a.block_tet_distortion_activation)))
                if a.block_tet_expansion_activation is not None:
                    options.extend(('--tet-expansion-activation', str(a.block_tet_expansion_activation)))
                if a.block_jaw_overlap_onset_m is not None:
                    options.extend(('--jaw-overlap-onset-m', str(a.block_jaw_overlap_onset_m)))
                if a.block_residual_fixed_friction_potential:
                    options.append('--residual-fixed-friction-potential')
                if a.block_residual_constraint_coarse:
                    options.append('--residual-constraint-coarse')
                if a.block_tet_volume_floor is not None:
                    options.extend(('--tet-volume-floor', str(a.block_tet_volume_floor)))
                if a.block_tet_volume_path_limiter:
                    options.append('--tet-volume-path-limiter')
                if a.block_tet_volume_margin_recovery:
                    options.append('--tet-volume-margin-recovery')
            if name == '03_piper_soft_on_rigid':
                if a.piper_tet_volume_barrier is not None:
                    options.extend(('--tet-volume-barrier', str(a.piper_tet_volume_barrier)))
                if a.piper_tet_volume_barrier_at_floor:
                    options.append('--tet-volume-barrier-at-floor')
                if a.piper_tet_volume_floor is not None:
                    options.extend(('--tet-volume-floor', str(a.piper_tet_volume_floor)))
                if a.piper_tet_volume_path_limiter:
                    options.append('--tet-volume-path-limiter')
                if a.piper_support_overlap_onset_m is not None:
                    options.extend(('--support-overlap-onset-m', str(a.piper_support_overlap_onset_m)))
                if a.piper_support_overlap_gain is not None:
                    options.extend(('--support-overlap-gain', str(a.piper_support_overlap_gain)))
                if a.piper_settle_substeps is not None:
                    flag = '--settle-substeps'
                    if flag in options:
                        options[options.index(flag) + 1] = str(a.piper_settle_substeps)
                    else:
                        options.extend((flag, str(a.piper_settle_substeps)))
                if a.piper_settle_during_withdrawal:
                    options.append('--settle-during-withdrawal')
                if a.piper_tet_distortion_activation is not None:
                    options.extend(('--tet-distortion-activation', str(a.piper_tet_distortion_activation)))
            if (name == '02_franka_cloth_corner' and '--self-contact' in options
                    and '--shell-admission-crossing-depth-m' not in options):
                options.extend(('--shell-admission-crossing-depth-m', '.002'))
            if name == '02_franka_cloth_corner' and a.corner_substeps is not None:
                options[options.index('--substeps') + 1] = str(a.corner_substeps)
            if name == '02_franka_cloth_corner' and a.corner_residual_constraint_coarse:
                options.append('--residual-constraint-coarse')
            if name == '02_franka_cloth_corner' and a.corner_rigid_curvature is not None:
                options.append('--residual-rigid-curvature' if a.corner_rigid_curvature else '--no-residual-rigid-curvature')
            if name == '06_franka_rigid_on_cloth':
                if a.rigid_cloth_substeps is not None:
                    options[options.index('--substeps') + 1] = str(a.rigid_cloth_substeps)
                if a.rigid_cloth_persistent_rigid_friction:
                    options.append('--persistent-rigid-friction')
                if a.rigid_cloth_fixed_friction_potential:
                    options.append('--residual-fixed-friction-potential')
            if name == '05_w1_cylinder_soft_ball' and a.dual_substeps is not None:
                options[options.index('--substeps') + 1] = str(a.dual_substeps)
            if name == '05_w1_cylinder_soft_ball' and a.dual_persistent_rigid_friction is not None:
                options.append('--persistent-rigid-friction' if a.dual_persistent_rigid_friction else '--no-persistent-rigid-friction')
            if name in a.coupled_constraint_scenes and '--residual-constraint-coarse' not in options:
                options.append('--residual-constraint-coarse')
            if name == '04_w1_bag_packing' and a.bag_complete_constraint_tree:
                if '--residual-constraint-coarse' not in options:
                    options.append('--residual-constraint-coarse')
                options.append('--residual-constraint-complete-tree')
            if name == '04_w1_bag_packing' and a.bag_substeps is not None:
                options[options.index('--substeps') + 1] = str(a.bag_substeps)
            if name == '04_w1_bag_packing' and a.bag_residual_fixed_friction_potential:
                options.append('--residual-fixed-friction-potential')
            if name == '04_w1_bag_packing' and a.bag_no_elastic_shape_response:
                options.append('--no-elastic-shape-response')
            if name == '04_w1_bag_packing':
                scales = (('--static-soft-tangent-support-scale', a.bag_static_soft_tangent_support_scale),
                          ('--free-soft-tangent-support-scale', a.bag_free_soft_tangent_support_scale))
                for flag, value in scales:
                    if value is not None:
                        if flag in options:
                            options[options.index(flag) + 1] = str(value)
                        else:
                            options.extend((flag, str(value)))
            infer = tool(Path(entry['runner']).name, *shared, '--output', recording, *options)
            audit_command = tool(audit, audit_recording_argument, recording, '--report', quality)
            if name == '01_franka_soft_block':
                if comparison is not None:
                    audit_command.insert(audit_command.index('--report'), str(comparison.parent))
                audit_command.extend(('--check-geometry', '--qualify-hold'))
            if name == '02_franka_cloth_corner' and (a.corner_reference / 'run.json').is_file():
                audit_command.extend(('--reference', str(a.corner_reference.resolve()), '--drape-fidelity'))
            if name == '04_w1_bag_packing':
                audit_command.extend(('--recompute-finger-geometry', '--recompute-backed-paper-geometry',
                                      '--recompute-payload-grasp'))
            if name == '05_w1_cylinder_soft_ball':
                audit_command.extend(('--reference', str(a.dual_reference.resolve()), '--qualify-hold'))
            if name == '06_franka_rigid_on_cloth':
                audit_command.append('--check-grasp-geometry')
            render = tool(Path(entry['renderer']).name, '--recording', recording, '--output', video)
            status_file = recording / 'run.json'
        elif name == TWIST:
            expected_frames = 660
            cadence = ['--simulation-substeps', 3]
            if a.twist_adaptive_substeps is not None:
                cadence = ['--adaptive-substeps', '--match-native-pin-phase', '--split-rejected-cloth-intervals',
                           '--minimum-adaptive-substeps', a.twist_minimum_adaptive_substeps,
                           '--maximum-adaptive-substeps', a.twist_adaptive_substeps]
            if a.twist_residual_iterations is not None:
                cadence.extend(('--residual-iterations', a.twist_residual_iterations))
            if a.twist_admission_maximum_stretch is not None:
                cadence.extend(('--shell-admission-maximum-stretch', a.twist_admission_maximum_stretch))
            if a.twist_admission_minimum_area is not None:
                cadence.extend(('--shell-admission-minimum-area', a.twist_admission_minimum_area))
            if a.twist_admission_crossing_depth_m is not None:
                cadence.extend(('--shell-admission-crossing-depth-m', a.twist_admission_crossing_depth_m))
            if a.twist_residual_crossing_recovery:
                cadence.append('--residual-crossing-transport-recovery')
            if a.twist_residual_self_path_transport_recovery:
                cadence.append('--residual-self-path-transport-recovery')
            if a.twist_residual_coupled_shell_recovery:
                cadence.append('--residual-coupled-shell-recovery')
            if a.twist_residual_shell_boundary_carrier:
                cadence.append('--residual-shell-boundary-carrier')
            if a.twist_boundary_transition_rings is not None:
                cadence.extend(('--shell-boundary-transition-rings', a.twist_boundary_transition_rings))
            if a.twist_path_subdivision_depth:
                cadence.extend(('--path-subdivision-depth', a.twist_path_subdivision_depth))
            infer = tool('record_cloth_twist_model.py', *shared, '--output', recording, *cadence,
                         '--frames', min(a.frames, expected_frames) if trial else expected_frames)
            if not trial:
                infer.extend(('--test-final', '--state-interval', '60'))
            audit_command = tool('audit_official_cloth_twist.py', '--reference', a.twist_reference.resolve(),
                                 '--recording', recording, '--report', quality,
                                 '--crossing-stride', '1', '--test-saved-final')
            render = tool('render_official_cloth_twist.py', '--reference', a.twist_reference.resolve(),
                          '--recording', recording, '--output', video)
            status_file = recording / 'recording.json'
        else:
            expected_frames = 300
            status_file = recording.with_suffix('.json')
            infer = tool('run_rigid_contact_live.py', *shared, '--demo', 'contacts.example_domino_spiral',
                         '--frames', min(a.frames, expected_frames) if trial else expected_frames,
                         '--simulation-substeps', a.domino_substeps, '--headless', '--report', status_file)
            if a.domino_contact_phase_damping:
                infer.append('--residual-rigid-contact-phase-damping')
            if a.domino_rigid_overlap_onset_m is not None:
                infer.extend(('--residual-rigid-overlap-onset-m', str(a.domino_rigid_overlap_onset_m)))
            if name == DOMINO[1]:
                infer.extend(('--friction', '.65'))
            if not trial:
                infer.append('--test-final')
            paired = [comparison] if comparison is not None else []
            audit_command = tool('audit_rigid_held_rollout.py', '--reference', DOMINO_REFERENCE[name],
                                 '--recordings', status_file, *paired, '--output', quality, '--require-full-rollout')
            render = tool('render_domino_recording.py', '--recording', status_file, '--output', video)

        full_inference_command = list(infer)
        record = json.loads(status_file.read_text()) if status_file.is_file() else {}
        required_frames = min(a.frames, expected_frames) if trial else expected_frames
        committed = (record.get('status') in ('COMPLETE', 'INFERENCE_EXECUTED', 'MODEL_RECORDING_COMPLETE')
                     and record.get('frames_completed', record.get('frames')) == required_frames
                     and record.get('checkpoint_sha256') == result['checkpoint_sha256']
                     and record.get('learning_enabled', True))
        if a.resume and committed:
            code = 0
        else:
            prior = recording if recording.is_dir() else status_file
            if a.resume and prior.exists():
                archive = output / 'interrupted' / name
                archive.mkdir(parents=True, exist_ok=True)
                prefix = archive / f'{len(list(archive.iterdir())):03d}'
                prior.rename(prefix)
                archived_report = prefix / status_file.name if prefix.is_dir() else prefix
                if name == TWIST and record and archived_report.is_file():
                    states = sorted(path for path in prefix.glob('state_frame_*.pt')
                                    if int(path.stem.rsplit('_', 1)[-1]) < required_frames)
                    if states:
                        infer.extend(('--resume-recording', str(prefix), '--resume-state', str(states[-1]),
                                      '--resume-interrupted-recording'))
                case.setdefault('interrupted_artifacts', []).append(str(prefix))
                for stage in ('inference', 'quality_audit', 'baseline_quality_audit', 'render',
                              'quality_passed', 'quality_report', 'quality_review', 'baseline_measurements',
                              'video', 'partial_render', 'partial_video', 'performance', 'window_inference'):
                    case.pop(stage, None)
            code = run(name, 'inference', infer, cpu_env if a.device == 'cpu' else env)
            record = json.loads(status_file.read_text()) if status_file.is_file() else {}
        frames = record.get('frames_completed', record.get('frames', 0))
        complete = (code == 0 and frames == required_frames
                    and record.get('checkpoint_sha256') == result['checkpoint_sha256']
                    and record.get('learning_enabled', True))
        case.update(recording=str(status_file), frames=frames, authored_frames=expected_frames,
                    status='ENTRY_CHECK_COMPLETE' if complete and trial else 'RECORDED' if complete else 'INCOMPLETE')
        if timing := record.get('frame_timing'):
            case['frame_timing'] = {**timing, 'covers_all_recorded_frames': timing['frames_timed'] == frames}
        headless_rate = measured_frame_rate(record, frames) if complete else None
        performance = case.setdefault('performance', {})
        performance['headless'] = headless_rate
        if not complete or trial or headless_rate is None or not headless_rate['device'].startswith('cuda:'):
            performance['gpu_over_10_fps'] = None
        else:
            performance['gpu_over_10_fps'] = headless_rate['fps'] > 10.
        if a.measure_live_fps and complete:
            live_recording = output / 'live_recordings' / name
            live_recording.parent.mkdir(exist_ok=True)
            live_command = full_inference_command
            if name in DOMINO:
                live_file = live_recording.with_suffix('.json')
                live_command[live_command.index('--report') + 1] = str(live_file)
                live_command.remove('--headless')
                prior_live = live_file
            else:
                live_file = live_recording / status_file.name
                live_command[live_command.index('--output') + 1] = str(live_recording)
                live_command.append('--window')
                prior_live = live_recording
            previous_window = case.get('window_inference', {})
            if (a.resume and previous_window.get('command') == live_command
                    and previous_window.get('exit_code') == 0 and live_file.is_file()):
                live_code = 0
            else:
                if prior_live.exists():
                    archive = output / 'interrupted' / f'{name}_window'
                    archive.mkdir(parents=True, exist_ok=True)
                    previous_attempt = archive / f'{len(list(archive.iterdir())):03d}'
                    prior_live.rename(previous_attempt)
                    if name in DOMINO and live_file.with_suffix('.npz').is_file():
                        live_file.with_suffix('.npz').rename(previous_attempt.with_suffix('.npz'))
                live_code = run(name, 'window_inference', live_command, window_env)
            live_run = json.loads(live_file.read_text()) if live_file.is_file() else {}
            live_frames = live_run.get('frames_completed', live_run.get('frames', 0))
            live_rate = measured_frame_rate(live_run, live_frames, live=True)
            performance['window'] = None
            if (live_code == 0 and live_frames == frames and live_run.get('status') == record.get('status')
                    and live_run.get('checkpoint_sha256') == result['checkpoint_sha256']
                    and live_run.get('learning_enabled', True) and headless_rate and live_rate
                    and live_rate['device'] == headless_rate['device']):
                try:
                    identical = paired_recording_equal(name, status_file, live_file)
                except (OSError, ValueError, KeyError):
                    identical = False
                performance['window'] = {**live_rate, 'recording': str(live_file), 'bitwise_trajectory_match': identical}
        if complete and not trial:
            if audit_command is not None and not (a.resume and committed and quality.is_file() and 'quality_passed' in case):
                audit_code = run(name, 'quality_audit', audit_command, cpu_env)
                if quality.is_file():
                    case['quality_report'] = str(quality)
                    assessment = json.loads(quality.read_text())
                    if assessment.get('status') in ('PASS', 'FAIL'):
                        case['quality_passed'] = audit_code == 0 and assessment['status'] == 'PASS'
                    elif name in DOMINO:
                        candidate = assessment['runs'][0]
                        case['quality_passed'] = candidate['full_rollout_gate'] == 'PASS'
                        case['contiguous_toppled'] = candidate['model']['contiguous_toppled']
                    elif name == '01_franka_soft_block' and audit_code == 0:
                        case['quality_review'] = 'Recorded task, height, slip and deformation measurements require matched review'
            elif audit_command is None:
                case['quality_passed'] = record.get('test_final') == 'PASS'
            compare_metrics = name in BASELINE_METRICS or name == '05_w1_cylinder_soft_ball'
            if comparison is not None and compare_metrics and quality.is_file() and 'baseline_measurements' not in case:
                baseline_quality = quality.with_suffix('.baseline.json')
                source_audit = list(audit_command)
                source_audit[source_audit.index('--recording') + 1] = str(comparison.parent)
                source_audit[source_audit.index('--report') + 1] = str(baseline_quality)
                code = run(name, 'baseline_quality_audit', source_audit, cpu_env)
                if baseline_quality.is_file():
                    prior = json.loads(baseline_quality.read_text())
                    current = json.loads(quality.read_text())
                    case['baseline_measurements'] = {'report': str(baseline_quality), 'source': str(comparison),
                                                     'audit_exit_code': code,
                                                     'candidate_minus_baseline': archive_deltas(name, current, prior)}
            if quality.is_file() and 'baseline_measurements' not in case:
                measured = embedded_baseline_review(name, json.loads(quality.read_text()), quality,
                                                    comparison, a.twist_reference)
                if measured is not None:
                    case['baseline_measurements'] = measured
        if complete and not a.no_render and not trial and not (a.resume and committed and case.get('video') and video.is_file()):
            case['video'] = str(video) if run(name, 'render', render, cpu_env) == 0 else None
        if (not complete and not trial and frames and frames < expected_frames
                and record.get('checkpoint_sha256') == result['checkpoint_sha256']
                and record.get('status') in ('FAILED', 'MODEL_RECORDING_INCOMPLETE')
                and name in ('01_franka_soft_block', TWIST)):
            case['quality_passed'] = False
            if not a.no_render:
                attempt = len(case.get('interrupted_artifacts', ())) + 1
                partial_video = video.with_stem(f'{video.stem}_prefix_{frames:04d}_{attempt:02d}')
                partial_render = [*render[:-1], str(partial_video)]
                if name == TWIST:
                    partial_render.append('--allow-partial')
                if run(name, 'partial_render', partial_render, cpu_env) == 0:
                    case['partial_video'] = str(partial_video)
        write_json(report_path, result)
        print(f'{name} {case["status"]} {frames}/{expected_frames}', flush=True)
    if a.frames is not None:
        result['status'] = ('ENTRY_CHECK_COMPLETE' if all(case['status'] == 'ENTRY_CHECK_COMPLETE'
                                                        for case in result['cases'].values()) else 'INCOMPLETE_ENTRY_CHECK')
    else:
        result['status'] = 'REQUIRES_REVIEW'
        result['recorded_cases'] = sum(case['status'] == 'RECORDED' for case in result['cases'].values())
        result['quality_passed_cases'] = sum(case.get('quality_passed') is True for case in result['cases'].values())
        result['quality_failed_cases'] = sum(case.get('quality_passed') is False for case in result['cases'].values())
        result['video_count'] = sum(bool(case.get('video')) for case in result['cases'].values())
        result['gpu_over_10_fps_cases'] = sum(case.get('performance', {}).get('gpu_over_10_fps') is True
                                             for case in result['cases'].values())
        baseline_review = output / 'baseline_comparison.json'
        write_json(baseline_review, dict(checkpoint_sha256=result['checkpoint_sha256'],
            comparisons={name: case.get('baseline_measurements') for name, case in result['cases'].items()},
            directions={name: baseline_directions(name, case.get('baseline_measurements'))
                        for name, case in result['cases'].items()}))
        result['baseline_comparison'] = str(baseline_review)
        write_review(output, result)
    write_json(report_path, result)


if __name__ == '__main__':
    main()
