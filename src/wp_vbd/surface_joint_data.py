"""Qualified weighted-contact joint episodes with explicit input channels."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from .mixed_contact_data import STATIC_FIELDS, restore_source
from .data import State
from . import math3d as so3
from .surface_joint_scene import CONTRACT, SurfaceJointScene, export_model
from .surface_joint_runtime import SurfaceJointCollisionOracle


JOINT_FIELDS = ('joint_X_p', 'joint_X_c', 'joint_axis', 'joint_dof_dim', 'joint_q_start',
                'joint_target_q_start', 'joint_enabled', 'joint_target_ke', 'joint_target_kd',
                'joint_limit_lower', 'joint_limit_upper', 'joint_limit_ke', 'joint_limit_kd',
                'joint_mimic_joint')


def restore_joint_source(model, source):
    roundoff = restore_source(model, source)
    for name in JOINT_FIELDS:
        value = getattr(model, name, None)
        if value is None:
            if 'source__'+name in source: raise ValueError('Joint source field disappeared: '+name)
            continue
        if not np.array_equal(value.numpy(), source['source__'+name]):
            raise ValueError('Authored finite-joint field changed: '+name)
    return roundoff


def tape_states(scene, arrays, device, *, state_device=None):
    """Convert frame-end pose and motor buffers to canonical contact states."""
    count, particles = arrays['particle_position'].shape[:2]
    bodies = arrays['body_pose'].shape[1]

    def take(key):
        return torch.as_tensor(arrays[key], device=device, dtype=torch.float64)

    pose = take('body_pose')
    rotation = so3.normalize(pose[..., 3:])
    x = scene.rest_x[None].expand(count, -1, -1).clone()
    q = scene.rest_q[None].expand(count, -1, -1).clone()
    v, omega = torch.zeros_like(x), torch.zeros_like(x)
    x[:, :particles] = take('particle_position')
    body_slice = slice(particles, particles + bodies)
    x[:, body_slice] = pose[..., :3] + so3.rotate(rotation, scene.body_com[body_slice])
    q[:, body_slice] = rotation
    v[:, :particles] = take('particle_velocity')
    body_rate = take('body_velocity')
    v[:, body_slice], omega[:, body_slice] = body_rate[..., :3], body_rate[..., 3:]

    previous = scene.joint_spec.coordinate_offset[None, :, 3].expand(count, -1)
    angle = scene.joint_coordinates(State(x, q, v, omega), previous, jacobian=False).axis[..., 3]
    angle = torch.as_tensor(np.unwrap(angle.detach().cpu().numpy(), axis=0), device=device, dtype=x.dtype)
    angle = torch.where(scene.joint_spec.angular_mode == 1, angle, 0.)
    initialized = torch.ones(count, device=device, dtype=torch.bool)
    initialized[0] = False
    # Every stored command applies to the incoming interval of that sample.
    command = take('motor_target')[1:]
    indices = scene.joint_spec.target_index
    target = command[:, indices.clamp_min(0)] * (indices >= 0)
    target = torch.cat((target, target[-1:]), 0)
    states = dict(x=x, q=q, v=v, omega=omega, history__pin_x_prev=x[:, scene.fixed_particle_ids].clone(),
        history__pin_initialized=initialized, history__joint_angle_prev=angle,
        input_pin_x=x[:, scene.fixed_particle_ids].clone(), input_force=torch.zeros_like(x), input_torque=torch.zeros_like(x),
        input_joint_target=target, input_joint_target_rate=torch.zeros_like(target), input_joint_effort=torch.zeros_like(target))
    return {key:value.to(state_device or device) for key,value in states.items()}


def load_piper_tape(path, wp, newton, device='cpu', *, state_device=None, allow_supported_recovery=False,
                    grasp_calibration_windows=None):
    """Rebuild the same asset against a sealed, independently simulated VBD tape."""
    from .newton_source import newton_revision
    from .piper_soft_place_scene import build, verify_recorded_asset

    proof = json.loads(Path(path).read_text())
    grasp_recovery = proof['schema'] == 'piper_native_vbd_grasp_recovery_v1'
    recovery = grasp_recovery or proof['schema'] == 'piper_native_vbd_recovery_v1'
    if proof['schema'] != 'piper_native_vbd_tape_v1' and not recovery:
        raise ValueError('Native Piper tape proof required')
    folder = Path(proof['recording'])
    for filename in ('run.json', 'trajectory.npz'):
        with (folder/filename).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != proof['sha256'][filename]:
                raise ValueError(f'Native Piper tape changed: {filename}')
    run = json.loads((folder/'run.json').read_text())
    if (run['status'] != 'COMPLETE' or run['scene'] != 'research.piper_soft_place'
            or run['mode'] not in ('continuous_pure_vbd_teacher', 'continuous_pure_vbd_continuation')
            or run['newton_source']['revision'] != newton_revision() or run['nn_backbone_calls']
            or not run['native_dynamics_calls'] or not run['endpoint_audit']['valid']):
        raise ValueError('Audited pure VBD endpoint data required')
    if recovery:
        audit_file = Path(proof['quality_report'])
        with audit_file.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != proof['quality_report_sha256']:
                raise ValueError('Piper recovery quality report changed')
        audit = json.loads(audit_file.read_text())
        if audit.get('supported_recovery_only', False) and not allow_supported_recovery:
            raise ValueError('This Piper recovery covers only an already supported stack')
        accepted_audit = audit['status'] == 'PASS'
        if grasp_recovery:
            certified = [window['requested_time_s'] for window in audit.get('qualified_grasp_windows', ())
                         if window['passed']]
            accepted_audit = (bool(grasp_calibration_windows)
                              and proof['source_start_time_s'] == run['source_start_time_s']
                              and abs(proof['observation_dt_s'] - run['physical_dt']) < 1e-12
                              and all(any(lower <= first + 1e-9 and first < last <= upper + 1e-9
                                          for lower, upper in certified)
                                      for first, last in grasp_calibration_windows or ()))
        if (run['mode'] != 'continuous_pure_vbd_continuation' or not run['source_start_frame'] > 0
                or run['learning_enabled'] or run['dynamics_backend'] != 'native_vbd'
                or run['native_dynamics_calls'] != run['physical_substeps']
                or run['teacher_trajectory_reads'] or not accepted_audit
                or audit['run_sha256'] != proof['sha256']['run.json']
                or audit['trajectory_sha256'] != proof['sha256']['trajectory.npz']
                or audit['source_start_time_s'] != run['source_start_time_s']):
            raise ValueError('Piper recovery requires a sealed audit covering the requested supervision')
    asset = verify_recorded_asset(run['asset'], run['asset_sha256'], folder / 'asset/piper_prepared.urdf')
    parameters = run['physical_parameters']
    with TemporaryDirectory(prefix='wp-piper-tape-') as output:
        example = build(wp, newton, asset=asset, output=output, device=device, initialize_controls=False,
                        friction=parameters['friction'], material_mu=parameters.get('material_mu',5000.),
                        material_lambda=parameters.get('material_lambda',5000.))
    coordinates = np.asarray(run['reference_joint_coordinates'], dtype=np.float32)
    example.model.joint_q.assign(coordinates)
    reference = example.model.state()
    newton.eval_fk(example.model, example.model.joint_q, example.model.joint_qd, reference)
    wp.copy(example.model.body_q, reference.body_q)
    example.model.joint_target_q.assign(coordinates)
    scene = export_model(example.model, run['solver_configuration'], run['scene'], newton, run['physical_dt'], device)
    scene.metadata.update(detection_motion_budget=.012, bounded_motion_forecast_target_only=True,
                          force_aware_material_anticipation=True, compact_numerical_diagnostics=True,
                          inertial_incremental_joint_carrier=True)
    scene.geometry_oracle = SurfaceJointCollisionOracle(example.model, scene, wp, newton)
    with np.load(folder/'trajectory.npz', allow_pickle=False) as archive:
        arrays = {key:archive[key] for key in ('particle_position','particle_velocity','body_pose','body_velocity','physical_time','motor_target')}
        if (not np.array_equal(archive['particle_material_rest'], example.model.particle_q.numpy())
                or not np.array_equal(archive['tets'], example.model.tet_indices.numpy())):
            raise ValueError('Piper material topology or rest pose changed')
        if run['source_start_frame'] == 0 and not np.allclose(
                arrays['body_pose'][0], reference.body_q.numpy(), atol=2e-5, rtol=0):
            raise ValueError('Piper VBD tape and reconstructed initial joint frames differ')
        if recovery:
            start_pose = _recovery_parent(proof, run, arrays, archive, keys=('asset_sha256', 'physical_parameters'))
            if not np.allclose(start_pose, reference.body_q.numpy(), atol=2e-5, rtol=0):
                raise ValueError('Piper recovery has different authored initial joint frames')
    if len(arrays['physical_time']) < 2 or not np.allclose(np.diff(arrays['physical_time']), run['physical_dt'], atol=1e-12, rtol=0):
        raise ValueError('The native tape requires uniformly observed endpoints')
    return scene, tape_states(scene, arrays, device, state_device=state_device)


def load_w1_bag_tape(path, wp, newton, device='cpu', *, state_device=None, grasp_transport=False):
    """Rebuild a checked, continuous native W1 bag reference."""
    return _load_w1_tape(path, wp, newton, device, state_device=state_device, dual=False,
                         grasp_transport=grasp_transport)


def load_w1_dual_tape(path, wp, newton, device='cpu', *, state_device=None):
    """Rebuild an audited W1 reference or offline own-state recovery tape."""
    return _load_w1_tape(path, wp, newton, device, state_device=state_device, dual=True)


def _recovery_parent(proof, run, arrays, archive, *, keys, target_field='motor_target', check_tets=False,
                     allow_prefix=False):
    """Verify the native continuation starts at the identified learned state."""
    parent = Path(run['source_motor_schedule']).resolve()
    if parent != Path(proof['parent_recording']).resolve():
        raise ValueError('Recovery source recording changed')
    for filename in ('run.json', 'trajectory.npz'):
        with (parent / filename).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != proof['parent_sha256'][filename]:
                raise ValueError(f'Recovery source changed: {filename}')
    source = json.loads((parent / 'run.json').read_text())
    dimensions = {'rigid_size_scale': 1., 'soft_size_scale': [1., 1., 1.]} if check_tets else {}
    if (source['mode'] != 'shared_network_inference' or source['status'] != 'COMPLETE'
            or not source['nn_backbone_calls'] or source.get('teacher_trajectory_reads', 0)
            or any(source['forbidden_solver_calls'].values())
            or any(source[key] != run[key] for key in ('scene', *keys))
            or source.get('prospective_case') != run.get('prospective_case')
            or any(source.get(key, default) != run.get('physical_parameters', {}).get(key, default)
                   for key, default in dimensions.items())):
        raise ValueError('Recovery requires a complete independently inferred parent with matching physical parameters')
    frame = run['source_start_frame']
    with np.load(parent / 'trajectory.npz', allow_pickle=False) as tape:
        parent_time = tape['physical_time']
        observations = run['observation_hz'] // run['control_hz']
        observed_steps = len(arrays['physical_time']) - 1
        intervals, remainder = divmod(observed_steps, max(1, observations))
        stop = frame + intervals + 1
        if (not 0 < frame < len(parent_time) - 1 or observations < 1
                or observations * run['control_hz'] != run['observation_hz']
                or not np.allclose(np.diff(parent_time), 1 / run['control_hz'], atol=1e-9, rtol=0)
                or parent_time[frame] != run['source_start_time_s']
                or intervals < 1 or remainder or stop > len(parent_time)
                or (not allow_prefix and stop != len(parent_time))
                or not np.array_equal(arrays['motor_target'][0], tape[target_field][frame])
                or not np.array_equal(arrays['motor_target'][1:],
                                      np.repeat(tape[target_field][frame + 1:stop], observations, axis=0))
                or any(not np.array_equal(arrays[key][0], tape[key][frame]) for key in (
                    'particle_position', 'particle_velocity', 'body_pose', 'body_velocity'))
                or not np.array_equal(archive['faces'], tape['faces'])
                or (check_tets and not np.array_equal(archive['tets'], tape['tets']))):
            raise ValueError('Recovery endpoint or subsequent recorded motor inputs changed')
        return tape['body_pose'][0]


def _load_w1_tape(path, wp, newton, device, *, state_device, dual, grasp_transport=False):
    from .newton_source import newton_revision

    schema = 'w1_dual_native_vbd_tape_v1' if dual else 'w1_bag_native_vbd_tape_v1'
    scene_name = 'research.w1_dual_grasp' if dual else 'research.w1_bag'
    proof = json.loads(Path(path).read_text())
    recovery_schema = 'w1_dual_native_vbd_recovery_v1' if dual else 'w1_bag_native_vbd_recovery_v1'
    recovery = proof['schema'] == recovery_schema
    if proof['schema'] != schema and not recovery:
        raise ValueError(f'Use an audited {scene_name} reference')
    folder = Path(proof['recording'])
    for filename in ('run.json', 'trajectory.npz'):
        with (folder / filename).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != proof['sha256'][filename]:
                raise ValueError(f'Native W1 tape changed: {filename}')
    run = json.loads((folder / 'run.json').read_text())
    expected_mode = 'continuous_pure_vbd_continuation' if recovery else 'continuous_pure_vbd_teacher'
    if (run['status'] != 'COMPLETE' or run['scene'] != scene_name or bool(run['source_start_frame']) != recovery
            or run['mode'] != expected_mode or run['newton_source']['revision'] != newton_revision()
            or run['nn_backbone_calls'] or not run['native_dynamics_calls'] or not run['endpoint_audit']['valid']):
        raise ValueError('Complete native W1 reference required')
    if recovery and (run['learning_enabled'] or run['dynamics_backend'] != 'native_vbd'
                     or run['native_dynamics_calls'] != run['physical_substeps']):
        raise ValueError('W1 recovery requires independent native dynamics at every offline substep')
    if dual:
        from .w1_dual_grasp_scene import build
        audit = run['native_task_audit']
        if recovery:
            if (run['full_authored_timeline_recorded'] or run['release']
                    or not audit['finite']
                    or not audit.get('original_hold_clearance_passed', audit['both_objects_lifted'])
                    or audit['both_objects_dropped']
                    or not audit['minimum_tet_ratio'] > .2):
                raise ValueError('Native W1 recovery must hold both payloads through the end')
        elif not audit['accepted']:
            raise ValueError('The native reference must hold both W1 payloads')
        options = run['physical_parameters']
    else:
        from .w1_bag_scene import build

        if grasp_transport:
            if not recovery:
                raise ValueError('Transport fitting requires an independently integrated continuation')
            transport = _w1_bag_grasp_transport(proof, run)
        else:
            containment = proof['containment']
            if (not containment['final_interval_frames']
                    or containment['inside_final_interval_frames'] != containment['final_interval_frames']):
                raise ValueError('The native W1 reference must retain final bag containment')
            if recovery and (containment['status'] != 'PASS' or not containment['original_final_interval_complete']
                             or containment['source_start_time_s'] != run['source_start_time_s']
                             or containment['source_trajectory_sha256'] != proof['sha256']['trajectory.npz']):
                raise ValueError('Use a sealed bag containment audit on the original authored clock')
        options = {key: run[key] for key in ('friction', 'bag_profile', 'bag_grip')}
        if 'native_bag_material' in run:
            if run['native_bag_material'] != run['bag_material']:
                raise ValueError('Native W1 material coefficients differ from the recording metadata')
            options['bag_material'] = run['native_bag_material']
    asset = Path(run['asset'])
    with asset.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != run['asset_sha256']:
            raise ValueError('Native W1 asset changed')
    with TemporaryDirectory(prefix='wp-w1-bag-tape-') as output:
        example = build(wp, newton, asset=asset, output=output, device=device, initialize_controls=False,
                        **options)
    model = example.model
    coordinates = np.asarray(run['reference_joint_coordinates'], dtype=np.float32)
    model.joint_q.assign(coordinates)
    reference = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, reference)
    wp.copy(model.body_q, reference.body_q)
    model.joint_target_q.assign(coordinates)
    configuration = run['solver_configuration']
    motion_budget = run.get('detection_motion_budget_m', .012) if 'native_bag_material' in run else .012
    if not dual and configuration.get('particle_enable_self_contact'):
        from .self_contact_scene import export_model as export_self
        from .self_contact_runtime import SelfContactCollisionOracle

        scene = export_self(model, configuration, run['scene'], newton, run['physical_dt'], device,
                            motion_budget=motion_budget, full_surface=True, allow_mimic=True,
                            broad_phase='gpu_bvh' if torch.device(device).type == 'cuda' else 'kdtree')
        oracle = SelfContactCollisionOracle
    else:
        scene = export_model(model, configuration, run['scene'], newton, run['physical_dt'], device)
        oracle = SurfaceJointCollisionOracle
    scene.metadata.update(detection_motion_budget=motion_budget, bounded_motion_forecast_target_only=True,
        force_aware_material_anticipation=True, compact_numerical_diagnostics=True,
        inertial_incremental_joint_carrier=True, soft_tangent_support_scale=run['soft_tangent_support_scale'],
        rigid_tangent_support_scale=64.)
    if 'native_bag_material' in run:
        scene.metadata.update(static_soft_tangent_support_scale=run.get('static_soft_tangent_support_scale'),
                              free_soft_tangent_support_scale=run.get('free_soft_tangent_support_scale'))
    scene.geometry_oracle = oracle(model, scene, wp, newton)
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('particle_position', 'particle_velocity', 'body_pose',
                                                'body_velocity', 'physical_time', 'motor_target')}
        start_pose = arrays['body_pose'][0]
        if recovery:
            keys = (('style', 'objects', 'friction', 'release', 'soft_lame_lambda') if dual else
                    ('friction', 'bag_profile', 'bag_grip', 'bag_material'))
            start_pose = _recovery_parent(proof, run, arrays, archive, keys=('asset_sha256', *keys),
                                          check_tets=dual)
        if (not np.array_equal(archive['particle_material_rest'], model.particle_q.numpy())
                or not np.array_equal(archive['faces'], model.tri_indices.numpy())
                or not np.allclose(start_pose, reference.body_q.numpy(), atol=2e-5, rtol=0)):
            raise ValueError('Native W1 asset coordinates or topology changed')
        if dual and not np.array_equal(archive['tets'], model.tet_indices.numpy()):
            raise ValueError('Native W1 soft payload topology changed')
    if not np.allclose(np.diff(arrays['physical_time']), run['physical_dt'], atol=1e-12, rtol=0):
        raise ValueError('Native W1 tape requires uniformly observed endpoints')
    if grasp_transport:
        scene.w1_bag_grasp_transport = transport
    states = tape_states(scene, arrays, device, state_device=state_device)
    if not dual and configuration.get('particle_enable_self_contact'):
        # The recorded first pose already supplies the accepted pin positions.
        states['history__pin_initialized'][0] = True
    return scene, states


def _w1_bag_grasp_transport(proof, run):
    transport = proof['grasp_transport']
    path = Path(transport['audit'])
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != transport['audit_sha256']:
            raise ValueError('The independent native contact audit has changed')
    audit = json.loads(path.read_text())
    if audit['source_trajectory_sha256'] != proof['sha256']['trajectory.npz']:
        raise ValueError('The contact audit must correspond to the loaded native tape')
    start, end = transport['start_time_s'], transport['end_time_s']
    if not np.isfinite([start, end]).all() or not run['source_start_time_s'] <= start < end:
        raise ValueError('The certified interval must be within the observed transport')
    left = audit['left_finger_geometry']
    times = run['source_start_time_s'] + np.arange(run['frames_completed'] + 1) * run['physical_dt']
    expected = times[(times >= start - 1e-9) & (times <= end + 1e-9)]
    if len(expected) < 3 or abs(start - expected[0]) > 1e-8 or abs(end - expected[-1]) > 1e-8:
        raise ValueError('The certified interval must align with the native observation clock')
    for finger_group in (left, left['right_payload_geometry']):
        rows = [row for row in finger_group['samples'] if start - 1e-9 <= row['time_s'] <= end + 1e-9]
        if (len(rows) != len(expected) or not np.allclose(
                [row['time_s'] for row in rows], expected, atol=1e-8, rtol=0.)
                or any(len(row['nearest_signed_gaps_m']) != 2
                       or any(gap is None or not np.isfinite(gap) or gap > 0.
                              for gap in row['nearest_signed_gaps_m']) for row in rows)):
            raise ValueError('Both hands must have two physical witnesses at every certified transport sample')
    return start, end


def load_w1_bag_distillation_tape(path, wp, newton, device='cpu', *, state_device=None):
    """Rebuild the W1 bag from a validated predecessor rollout for offline distillation."""
    import inspect

    from .newton_source import newton_revision
    from .w1_bag_scene import DURATION, build

    proof = json.loads(Path(path).read_text())
    if proof['schema'] != 'w1_bag_audited_model_tape_v1':
        raise ValueError('A sealed model distillation tape is required')
    folder = Path(proof['recording'])
    for name in ('run.json', 'trajectory.npz'):
        with (folder / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != proof['sha256'][name]:
                raise ValueError(f'W1 distillation source changed: {name}')
    audit_path = Path(proof['audit'])
    with audit_path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != proof['audit_sha256']:
            raise ValueError('The W1 distillation audit changed')
    run = json.loads((folder / 'run.json').read_text())
    audit = json.loads(audit_path.read_text())
    if (run['scene'] != 'research.w1_bag' or run['status'] != 'COMPLETE'
            or run['mode'] != 'shared_network_inference' or not run['full_authored_timeline_recorded']
            or run['newton_source']['revision'] != newton_revision()
            or run['teacher_trajectory_reads'] or run['optimizer_updates']
            or any(run['forbidden_solver_calls'].values())
            or audit['status'] != 'PASS' or not audit['containment_and_grasp_checks_passed']
            or audit['source_trajectory_sha256'] != proof['sha256']['trajectory.npz']):
        raise ValueError('Distillation requires a qualified complete independent W1 bag rollout')
    asset = Path(run['asset'])
    with asset.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != run['asset_sha256']:
            raise ValueError('W1 distillation asset changed')
    options = {key: run[key] for key in ('friction', 'bag_profile', 'bag_grip')}
    with TemporaryDirectory(prefix='wp-w1-bag-distillation-') as output:
        example = build(wp, newton, asset=asset, output=output, device=device, **options)
    model = example.model
    configuration = inspect.signature(newton.solvers.SolverVBD).bind(model,
        iterations=10, integrate_with_external_rigid_solver=False, particle_enable_self_contact=False,
        rigid_joint_linear_ke=1e6, rigid_joint_angular_ke=1e6, rigid_joint_linear_kd=0., rigid_joint_angular_kd=0.)
    configuration.apply_defaults()
    parameters = {key: value for key, value in configuration.arguments.items() if key not in ('model', 'collision_pipeline')}
    interval = 1 / 60
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('particle_position', 'particle_velocity', 'body_pose',
                                                'body_velocity', 'physical_time', 'motor_target')}
        clock = arrays['physical_time']
        if (len(clock) != run['frames_completed'] + 1 or abs(clock[-1] - DURATION) > 1e-9
                or not np.allclose(np.diff(clock), interval, rtol=0., atol=1e-12)
                or not np.array_equal(archive['faces'], model.tri_indices.numpy())
                or not np.allclose(arrays['body_pose'][0], example.state_0.body_q.numpy(), atol=2e-5, rtol=0.)
                or not np.array_equal(arrays['particle_position'][0], model.particle_q.numpy())):
            raise ValueError('The distillation tape must retain the authored asset, initial pose and control clock')
    scene = export_model(model, parameters, run['scene'], newton, interval, device)
    scene.metadata.update(detection_motion_budget=.012, bounded_motion_forecast_target_only=True,
        force_aware_material_anticipation=True, compact_numerical_diagnostics=True,
        inertial_incremental_joint_carrier=True, soft_tangent_support_scale=run['soft_tangent_support_scale'],
        rigid_tangent_support_scale=64.)
    scene.geometry_oracle = SurfaceJointCollisionOracle(model, scene, wp, newton)
    return scene, tape_states(scene, arrays, device, state_device=state_device)


def _load_rigid_cloth_recovery(proof, wp, newton, device, state_device):
    from .franka_reference_data import recorded_rigid_cloth_builder
    from .newton_source import newton_revision

    folder = Path(proof['recording'])
    for filename in ('run.json', 'trajectory.npz'):
        with (folder / filename).open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != proof['sha256'][filename]:
            raise ValueError(f'Native rigid-cloth recovery tape changed: {filename}')
    run = json.loads((folder / 'run.json').read_text())
    audit = proof['recovery_audit']
    if (run['status'] != 'COMPLETE' or run['scene'] != 'research.franka_vbd_rigid_cloth'
            or run['mode'] != 'continuous_pure_vbd_continuation' or not run['source_start_frame'] > 0
            or run['nn_backbone_calls'] or run['learning_enabled'] or not run['endpoint_audit']['valid']
            or run['newton_source']['revision'] != newton_revision()
            or run['native_dynamics_calls'] != run['physical_substeps']
            or audit['status'] != 'PASS' or not audit['recovery_only']
            or audit['run_sha256'] != proof['sha256']['run.json']
            or audit['trajectory_sha256'] != proof['sha256']['trajectory.npz']):
        raise ValueError('A sealed native Franka transfer and settling recovery is required')
    params = run['physical_parameters']
    build = recorded_rigid_cloth_builder(run, newton)
    e = build(wp, newton, device=device, initialize_controls=False,
              arm_drive_ke=params['arm_drive_ke'], grasp_height=params['grasp_height'],
              place_height=params['place_height_m'], grip_open=params['grip_open'],
              grip_closed=params['grip_closed'], friction=params['friction_override'])
    model = e.model
    coordinates = np.asarray(run['reference_joint_coordinates'], dtype=np.float32)
    model.joint_q.assign(coordinates)
    reference = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, reference)
    wp.copy(model.body_q, reference.body_q)
    model.joint_target_q.assign(coordinates)
    scene = export_model(model, run['solver_configuration'], run['scene'], newton, run['physical_dt'], device)
    scene.metadata.update(detection_motion_budget=.018, bounded_motion_forecast_target_only=True,
        force_aware_material_anticipation=True, compact_numerical_diagnostics=True,
        inertial_incremental_joint_carrier=True, soft_tangent_support_scale=8., rigid_tangent_support_scale=64.)
    scene.geometry_oracle = SurfaceJointCollisionOracle(model, scene, wp, newton)
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('particle_position', 'particle_velocity', 'body_pose',
                                                'body_velocity', 'physical_time', 'motor_target')}
        start_pose = _recovery_parent(proof, run, arrays, archive, keys=('physical_parameters',),
                                      target_field='joint_target')
        if (not np.array_equal(archive['particle_material_rest'], model.particle_q.numpy())
                or not np.array_equal(archive['faces'], model.tri_indices.numpy())
                or not np.allclose(start_pose, reference.body_q.numpy(), atol=2e-5, rtol=0)
                or not np.allclose(np.diff(arrays['physical_time']), run['physical_dt'], atol=1e-12, rtol=0)):
            raise ValueError('Native Franka recovery has different authored rest geometry or observation clock')
    return scene, tape_states(scene, arrays, device, state_device=state_device)


def load_franka_rigid_cloth_tape(path, wp, newton, device='cpu', *, state_device=None):
    """Recover the original cloth, free payload and actual drive inputs from an audited recording."""
    from .franka_reference_data import digest, rebuild, tensors
    from .newton_source import newton_revision

    proof = json.loads(Path(path).read_text())
    if proof.get('schema') == 'franka_rigid_cloth_native_recovery_v1':
        return _load_rigid_cloth_recovery(proof, wp, newton, device, state_device)
    folder = Path(proof['recording'])
    run = json.loads((folder / 'run.json').read_text())
    steps = run['physical_substeps']
    if (proof['status'] != 'PASS' or proof['mode'] != 'offline_vbd_reference'
            or proof['native_dynamics_calls'] != steps or proof['saved_states_checked'] != steps + 1
            or run['mode'] != proof['mode'] or run['status'] != 'COMPLETE'
            or run['scene'] != 'research.franka_vbd_rigid_cloth' or not run['full_authored_timeline_recorded']
            or run['reference_vbd_steps'] != steps or run['recording_stride_substeps'] != 1
            or run['newton_source']['revision'] != newton_revision() or run['teacher_trajectory_reads']):
        raise ValueError('A complete and audited native Franka rigid-cloth reference is required')
    for filename, expected in (('run.json', proof['run_sha256']), ('trajectory.npz', proof['trajectory_sha256']),
                               ('source_static.npz', run['source_static_sha256'])):
        if digest(folder / filename) != expected:
            raise ValueError(f'Native Franka rigid-cloth tape changed: {filename}')
    with np.load(folder / 'source_static.npz', allow_pickle=False) as source:
        example, scene = rebuild(run, source, wp, newton, device)
        offsets = source['source__joint_q_start'][scene.joint_spec.source_joint_ids.cpu().numpy()]
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as archive:
        if (len(archive['physical_time']) != steps + 1
                or not np.allclose(np.diff(archive['physical_time']), run['physical_dt'], atol=1e-12, rtol=0)
                or not np.array_equal(archive['input_joint_target_raw'], archive['joint_target'][1:])):
            raise ValueError('Uniform native endpoints with the actual incoming targets are required')
        states = tensors(scene, archive, device, joint_position_offsets=offsets)
    scene.metadata.update(detection_motion_budget=.018, bounded_motion_forecast_target_only=True,
        compact_numerical_diagnostics=True, inertial_incremental_joint_carrier=True,
        independent_object_motion_modes=True)
    scene.geometry_oracle = SurfaceJointCollisionOracle(example.model, scene, wp, newton)
    return scene, {key: value.to(state_device or device) for key, value in states.items()}


def load_reference(path, wp, newton, device='cpu', *, state_device=None):
    from .official import make_example
    from .general_joint_data import set_controls
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata']))
        values = {key: archive[key].copy() for key in archive.files if key != 'metadata'}
    if metadata.get('training_schema')=='authored_franka_substep_reference_v310':
        from .franka_reference_data import load_reference as load_authored_franka
        return load_authored_franka(path,wp,newton,device,state_device=state_device)
    if metadata['contract'] != CONTRACT or metadata['reference_final_check'] != 'PASS':
        raise ValueError('Qualified complete surface/joint reference required')
    example, solvers, _ = make_example(metadata['official_demo'], reference=False, preserve_defaults=True)
    if len(solvers) != 1 or not example.contacts._enable_rigid_soft_full_surface_contact:
        raise ValueError('Authored single-owner full-surface source required')
    roundoff = restore_joint_source(example.model, values)
    for name, value in metadata['source_soft_material'].items():
        if getattr(example.model, name) != value: raise ValueError('Soft contact material changed: '+name)
    current = export_model(example.model, solvers[0][1], metadata['official_demo'], newton, example.sim_dt, device)
    if current.metadata['solver_configuration'] != metadata['solver_configuration']:
        raise ValueError('Surface joint solver configuration changed')
    static = {}
    for name, value in current.values.items():
        recorded = torch.as_tensor(values[name], device=device, dtype=value.dtype)
        if not torch.equal(value, recorded): raise ValueError('Surface joint derived asset changed: '+name)
        static[name] = recorded
    spec = {}
    for name, value in vars(current.joint_spec).items():
        recorded = torch.as_tensor(values['joint__'+name], device=device, dtype=value.dtype)
        same = torch.equal(value, recorded) if not value.is_floating_point() else torch.allclose(value, recorded, atol=1e-12, rtol=1e-12)
        if not same: raise ValueError('Surface joint coordinate/material changed: '+name)
        if not torch.equal(value, recorded): roundoff['joint__'+name] = float((value-recorded).abs().max())
        spec[name] = recorded
    scene = SurfaceJointScene(static, metadata, SimpleNamespace(**spec))
    scene.current_device_static_roundoff = roundoff
    scene.geometry_oracle = SurfaceJointCollisionOracle(example.model, scene, wp, newton)
    names = ('x', 'q', 'v', 'omega', 'history__pin_x_prev', 'history__pin_initialized',
             'history__joint_angle_prev', 'input_pin_x', 'input_joint_target',
             'input_joint_target_rate', 'input_joint_effort', 'input_force', 'input_torque')
    states = {name: torch.as_tensor(values[name], device=state_device or device) for name in names}
    if any(not bool(torch.isfinite(value).all()) for value in states.values()):
        raise ValueError('Nonfinite weighted-contact training state or input')
    set_controls(scene, states, 0)
    return scene, states
