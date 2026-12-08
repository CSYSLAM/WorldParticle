"""Qualified native robot/cloth trajectories, rebuilt without a dynamics solver."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import ROOT
from .franka_reference_data import tensors
from .franka_cloth_corner_scene import build, layout
from .surface_joint_scene import export_model
from .surface_joint_runtime import SurfaceJointCollisionOracle
from .newton_source import newton_revision

SCHEMA = 'authored_robot_cloth_substeps_v1'
# v24 tapes still validate their stored static geometry, materials and joints
# against the reconstructed model below.
_BUILDER_V24 = '3d9a455208c431c6623edac7e70672d82329f38faa4b9334b52cb7cc66a7f084'
# The authored target graph changes only how the same IK kernels are submitted.
_BUILDER_BEFORE_TARGET_GRAPH = '48bb4cf82f1d9df647c252d96c84f0046fc088ae4133d53c4dd3a82aed25f8ae'
# Archived tapes used the same initial opening now supplied as the default.
_BUILDER_WITH_FIXED_OVERHEAD_OPENING = 'a0b29196332bbf0e7769d9dcd1d73454752785d9a02eb7152f74473018c576ab'
STATE_KEYS = ('x','q','v','omega','history__pin_x_prev','history__pin_initialized',
              'history__joint_angle_prev','input_pin_x','input_force','input_torque',
              'input_joint_target','input_joint_target_rate','input_joint_effort')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_policy(scene):
    # Match the inference entry, including accepted tangential contact memory.
    scene.metadata.update(detection_motion_budget=.012,bounded_motion_forecast_target_only=True,
        joint_tree_coarse_modes='scalar_tree_twelve_columns_v307',
        articulation_material_motion_modes=True,independent_object_motion_modes=True,
        soft_tangent_support_scale=64.,force_aware_material_anticipation=True,
        compact_numerical_diagnostics=True,repair_native_mimic_roundoff=True,
        surface_tangent_memory=True,surface_tangent_history_capacity=8192)


def load_reference(path,wp,newton,device='cpu',*,state_device=None):
    path=Path(path)
    if path.suffix == '.json':
        proof = json.loads(path.read_text())
        if proof['schema'] == 'franka_corner_audited_acquisition_tape_v1':
            return load_audited_acquisition(proof, wp, newton, device, state_device=state_device)
        return load_native_tape(path, wp, newton, device, state_device=state_device)
    proof=json.loads(path.with_suffix('.qualification.json').read_text())
    if proof['status']!='QUALIFIED_ROBOT_CLOTH_NATIVE_DATA' or proof['sha256']!=digest(path):
        raise ValueError('Exact qualified robot/cloth trajectory required')
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']));values={k:z[k].copy() for k in z.files if k!='metadata'}
    if meta['training_schema']!=SCHEMA or meta['newton_sha']!=newton_revision():
        raise ValueError('Robot/cloth schema or Newton version changed')
    allowed_builders = (_BUILDER_V24, _BUILDER_BEFORE_TARGET_GRAPH, _BUILDER_WITH_FIXED_OVERHEAD_OPENING,
                        digest(ROOT/'src/wp_vbd/franka_cloth_corner_scene.py'))
    if meta['builder_sha256'] not in allowed_builders:
        raise ValueError('Robot/cloth source builder changed')
    e=build(wp,newton,device=device,initialize_controls=False,**meta['build_options'])
    e.model.joint_q.assign(values['source__joint_q'])
    scratch=e.model.state()
    newton.eval_fk(e.model,e.model.joint_q,e.model.joint_qd,scratch)
    wp.copy(e.model.body_q,scratch.body_q)
    e.model.joint_target_q.assign(e.model.joint_q)
    if 'source__body_q' not in values:raise ValueError('Complete frozen source assets required')
    from .surface_joint_data import restore_joint_source
    restore_joint_source(e.model,values)
    scene=export_model(e.model,meta['solver_configuration'],meta['official_demo'],newton,meta['dt'],device)
    for key,value in scene.values.items():
        saved=torch.as_tensor(values[key],device=device,dtype=value.dtype)
        same=torch.allclose(value,saved,rtol=1e-10,atol=1e-10) if value.is_floating_point() else torch.equal(value,saved)
        if not same:raise ValueError('Robot/cloth derived asset changed: '+key)
    for prefix,spec in [('joint__',scene.joint_spec),('mimic__',scene.mimic_spec)]:
        for key,value in vars(spec).items():
            saved=torch.as_tensor(values[prefix+key],device=device,dtype=value.dtype)
            same=torch.allclose(value,saved,rtol=1e-10,atol=1e-10) if value.is_floating_point() else torch.equal(value,saved)
            if not same:raise ValueError('Robot/cloth joint changed: '+prefix+key)
    scene.metadata.update(meta)
    model_policy(scene)
    scene.geometry_oracle=SurfaceJointCollisionOracle(e.model,scene,wp,newton)
    states={k:torch.as_tensor(values[k],device=state_device or device) for k in STATE_KEYS}
    return scene,states


def load_audited_acquisition(proof, wp, newton, device, *, state_device=None):
    """Use a verified grasp acquisition from an archived model as offline labels."""
    from .franka_cloth_corner_scene import recorded_build_options
    from .self_contact_runtime import SelfContactCollisionOracle
    from .self_contact_scene import export_model as export_self_model
    from .surface_joint_data import tape_states

    directory = Path(proof['recording'])
    if any(digest(directory / name) != proof['sha256'][name] for name in ('run.json', 'trajectory.npz')):
        raise ValueError('The archived acquisition changed')
    audit_path = Path(proof['audit'])
    if digest(audit_path) != proof['audit_sha256']:
        raise ValueError('The archived acquisition audit changed')
    audit = json.loads(audit_path.read_text())
    run = json.loads((directory / 'run.json').read_text())
    if (run['scene'] != 'research.franka_cloth_corner' or run['status'] != 'COMPLETE'
            or run['mode'] != 'shared_network_inference' or not run['full_authored_timeline_recorded']
            or run['newton_source']['revision'] != newton_revision()
            or run['teacher_trajectory_reads'] or run.get('optimizer_updates', audit['optimizer_updates'])
            or any(run['forbidden_solver_calls'].values())
            or Path(audit['recording']).resolve() != directory.resolve()
            or audit['bilateral_corner_contact_fraction_during_hold'] != 1.
            or audit['corner_lift_m'] < .22 or audit['maximum_sampled_self_crossing_depth_m'] > 0.):
        raise ValueError('Archived acquisition requires sustained grasp and a clean sampled cloth surface')
    example = build(wp, newton, device=device, initialize_controls=False, **recorded_build_options(run))
    model = example.model
    with np.load(directory / 'trajectory.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('particle_position', 'particle_velocity', 'body_pose',
                                                'body_velocity', 'physical_time', 'motor_target')}
        start = arrays['motor_target'][0]
        model.joint_q.assign(start)
        initial = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, initial)
        wp.copy(model.body_q, initial.body_q)
        model.joint_target_q.assign(model.joint_q)
        if (not np.array_equal(archive['particle_material_rest'], example.material_rest)
                or not np.array_equal(archive['faces'], model.tri_indices.numpy())
                or not np.array_equal(arrays['particle_position'][0], model.particle_q.numpy())
                or not np.allclose(arrays['body_pose'][0], initial.body_q.numpy(), atol=2e-5, rtol=0.)
                or not np.allclose(np.diff(arrays['physical_time']), 1 / 60, atol=1e-12, rtol=0.)):
            raise ValueError('Archived acquisition must preserve the authored asset and control clock')
    stop = int(proof['last_acquisition_frame']) + 1
    if not 4 <= stop <= len(arrays['physical_time']) or arrays['physical_time'][stop - 1] > 1.2:
        raise ValueError('The archived acquisition scope ends at the initial lift')
    arrays = {key: value[:stop] for key, value in arrays.items()}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('The archived acquisition contains nonfinite values')
    scene = export_self_model(model, run['solver_configuration'], run['scene'], newton, 1 / 60,
                              device, motion_budget=.012, full_surface=True, allow_mimic=True)
    model_policy(scene)
    scene.metadata.update(persistent_self_contact_sides=False, inertial_incremental_joint_carrier=True,
                          offline_label_backend='audited_model_acquisition')
    scene.geometry_oracle = SelfContactCollisionOracle(model, scene, wp, newton)
    states = tape_states(scene, arrays, device, state_device=state_device)
    states['history__pin_initialized'].fill_(True)
    return scene, states


def load_native_tape(path, wp, newton, device='cpu', *, state_device=None):
    """Rebuild a certified native rollout or recovery on the full cloth contact graph."""
    from .franka_cloth_corner_scene import recorded_build_options
    from .self_contact_runtime import SelfContactCollisionOracle
    from .self_contact_scene import export_model as export_self_model
    from .surface_joint_data import _recovery_parent, tape_states

    proof = json.loads(path.read_text())
    recovery = proof['schema'] == 'franka_corner_native_vbd_recovery_v1'
    acquisition = proof['schema'] == 'franka_corner_native_vbd_acquisition_v1'
    if not (recovery or acquisition) and proof['schema'] != 'franka_corner_native_vbd_tape_v1':
        raise ValueError('An audited native cloth proof is required')
    folder = Path(proof['recording'])
    if recovery:
        audit_name = 'continuation_audit.json'
    elif acquisition:
        audit_name = 'acquisition_audit.json'
    else:
        audit_name = 'task_audit.json'
    if any(digest(folder / name) != proof['sha256'][name]
           for name in ('run.json', 'trajectory.npz', audit_name)):
        raise ValueError('Native cloth recording or its audit changed')
    run = json.loads((folder / 'run.json').read_text())
    audit = json.loads((folder / audit_name).read_text())
    mode = 'continuous_pure_vbd_continuation' if recovery else 'continuous_pure_vbd_teacher'
    if (run['scene'] != 'research.franka_cloth_corner' or run['status'] != 'COMPLETE'
            or run['mode'] != mode or (run['source_start_frame'] > 0) != recovery
            or run['nn_backbone_calls'] or run['learning_enabled'] or not run['endpoint_audit']['valid']
            or run['newton_source']['revision'] != newton_revision() or run.get('teacher_trajectory_reads', 0)
            or not run['native_dynamics_calls']
            or not run['solver_configuration']['particle_enable_self_contact']
            or audit['status'] != ('PASS_ACQUISITION_ONLY' if acquisition else 'PASS')
            or audit['trajectory_sha256'] != proof['sha256']['trajectory.npz']):
        raise ValueError('A sealed native rollout must finish acquisition and hold with self-contact')
    if recovery:
        if (run['native_dynamics_calls'] != run['physical_substeps']
                or audit['phase'] != 'acquisition' or audit['split'] != 'training'
                or audit['run_sha256'] != proof['sha256']['run.json']):
            raise ValueError('A recovery requires a separately qualified acquisition continuation')
    elif (run['source_start_time_s'] != 0.
          or (run['physical_seconds'] < 4. and not acquisition)
          or not run['reference_immutable_after_dynamics']
          or run['native_dynamics_calls'] != run['frames_completed'] * run['reference_refinement']
          or audit['recording_native_dynamics_calls'] != run['native_dynamics_calls']):
        raise ValueError('A frame-zero reference must certify the whole native task')
    if acquisition and (not audit['acquisition_only'] or audit['full_task_certified']
                        or not run['authored_motor_schedule'] or run['source_motor_schedule'] is not None
                        or not 1.1 <= run['physical_seconds'] < layout(run['grasp_style'])['duration']
                        or abs(audit['physical_seconds'] - run['physical_seconds']) > 1e-9):
        raise ValueError('An acquisition prefix must certify its recorded native interval')
    example = build(wp, newton, device=device, initialize_controls=False, **recorded_build_options(run))
    model = example.model
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('particle_position', 'particle_velocity', 'body_pose',
                                                'body_velocity', 'physical_time', 'motor_target')}
        coordinates = run.get('reference_joint_coordinates', arrays['motor_target'][0])
        model.joint_q.assign(np.asarray(coordinates, dtype=np.float32))
        initial = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, initial)
        wp.copy(model.body_q, initial.body_q)
        model.joint_target_q.assign(model.joint_q)
        source_pose = (_recovery_parent(proof, run, arrays, archive, allow_prefix=True,
                                       keys=('physical_parameters', 'robot_asset', 'grasp_style', 'fold_profile'))
                       if recovery else arrays['body_pose'][0])
        if (not np.array_equal(archive['particle_material_rest'], example.material_rest)
                or not np.array_equal(archive['faces'], model.tri_indices.numpy())
                or not np.allclose(source_pose, initial.body_q.numpy(), atol=2e-5, rtol=0)
                or not np.allclose(np.diff(arrays['physical_time']), run['physical_dt'], atol=1e-12, rtol=0)):
            raise ValueError('Cloth rest geometry, initial FK or observation clock changed')
        if not recovery:
            if (len(arrays['physical_time']) != run['frames_completed'] + 1
                    or not np.array_equal(arrays['particle_position'][0], model.particle_q.numpy())):
                raise ValueError('The reference must contain the entire authored cloth trajectory')
    scene = export_self_model(model, run['solver_configuration'], run['scene'], newton, run['physical_dt'],
                              device, motion_budget=.012, full_surface=True, allow_mimic=True)
    model_policy(scene)
    scene.metadata.update(persistent_self_contact_sides=False, inertial_incremental_joint_carrier=True)
    scene.geometry_oracle = SelfContactCollisionOracle(model, scene, wp, newton)
    states = tape_states(scene, arrays, device, state_device=state_device)
    # There are no prescribed pins on the authored free cloth.
    if len(scene.fixed_particle_ids):
        raise ValueError('Expected a free cloth without fixed particles')
    states['history__pin_initialized'].fill_(True)
    return scene, states
