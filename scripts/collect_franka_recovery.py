"""Continue perturbed, accepted Franka states with offline native VBD."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
PHASES = ('descend', 'pinch', 'lift')


def source(recording, teacher, revision, horizon, digest, *, allow_failed_prefix=False):
    run = json.loads((recording / 'run.json').read_text())
    actual, expected = dict(run['physical_parameters']), dict(teacher['physical_parameters'])
    if run['scene'] == teacher['scene'] == 'research.franka_vbd_block':
        from wp_vbd.franka_vbd_scene import DEFAULT_BLOCK_SIZE
        for parameters in (actual, expected):
            parameters.setdefault('block_size_m', list(DEFAULT_BLOCK_SIZE))
    failed_prefix = allow_failed_prefix and run['status'] == 'FAILED'
    if ((run['status'] != 'COMPLETE' and not failed_prefix) or run['mode'] != 'shared_network_inference'
            or any(run['forbidden_solver_calls'].values()) or run['teacher_trajectory_reads']
            or run['scene'] != teacher['scene'] or run['contact_mode'] != 'full'
            or run['newton_source']['revision'] != revision
            or any(actual.get(key) != expected.get(key) for key in actual.keys() | expected.keys())
            or run['initial_command_time'] != 0. or run['teacher_release'] is not None):
        raise ValueError(f'Expected an independent, matching complete model rollout: {recording}')
    path = recording / 'trajectory.npz'
    with np.load(path, allow_pickle=False) as archive:
        tape = {key: archive[key] for key in (
            'particle_position', 'particle_velocity', 'body_pose', 'body_velocity',
            'joint_target', 'physical_time', 'phase', 'particle_rest', 'tets')}
    if failed_prefix:
        frames = run['frames_completed']
        for key in ('particle_position', 'particle_velocity', 'body_pose', 'body_velocity', 'joint_target', 'physical_time'):
            tape[key] = tape[key][:frames+1]
        tape['phase'] = tape['phase'][:frames]
    times = tape['physical_time']
    if (len(times) != len(tape['phase']) + 1 or len(times) <= horizon
            or not np.allclose(np.diff(times), run['frame_dt'], rtol=0., atol=1e-9)):
        raise ValueError('Expected frame-end states and one control per model frame')
    points = tape['particle_position'].astype(np.float64)[:, tape['tets']]
    rest = tape['particle_rest'].astype(np.float64)[tape['tets']]
    ratio = np.linalg.det((points[:, :, 1:] - points[:, :, :1]) @
                          np.linalg.inv(rest[:, 1:] - rest[:, :1]))
    valid = ((ratio.min(1) >= .30) & (ratio.max(1) <= 2.)
             & (np.linalg.norm(tape['particle_velocity'], axis=-1).max(1) < 2.))
    valid[len(times) - horizon:] = False
    return tape, ratio.min(1), valid, digest(path)


def phase_candidates(tape, minimum_volume, valid, phase):
    # Phases describe the command of the next interval. The saved state at
    # that index is the true incoming state for that command.
    frames = np.flatnonzero((tape['phase'] == phase) & valid[:-1])
    if not len(frames):
        return []
    # Sample the compressed states across the phase before using nearby frames.
    bins = [group[np.argsort(minimum_volume[group], kind='stable')]
            for group in np.array_split(frames, min(6, len(frames)))]
    return [int(group[rank]) for rank in range(max(map(len, bins)))
            for group in bins if rank < len(group)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', type=Path, required=True, help='Qualified native Franka data used for asset and VBD policy')
    parser.add_argument('--training-recording', type=Path, required=True)
    parser.add_argument('--development-recording', type=Path, required=True)
    parser.add_argument('--allow-failed-training-prefix',action='store_true',
                        help='Supervise committed frame endpoints before a failed model step')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--training-per-phase', type=int, default=4)
    parser.add_argument('--development-per-phase', type=int, default=2)
    parser.add_argument('--horizon-frames', type=int, default=6)
    parser.add_argument('--phases', nargs='+', choices=(*PHASES, 'hold'), default=PHASES)
    parser.add_argument('--material-scale', type=float, default=1., help='Scale the two Lamé parameters during the VBD continuation')
    parser.add_argument('--friction', type=float, help='Set soft and shape friction during the VBD continuation')
    parser.add_argument('--minimum-volume-ratio', type=float, default=.12, help='Reject continuations that exceed the allowed compression')
    args = parser.parse_args()
    if min(args.training_per_phase, args.development_per_phase, args.horizon_frames) < 1:
        parser.error('Positive clip counts and horizon required')
    if len(set(args.phases)) != len(args.phases):
        parser.error('Select each recovery phase once')
    if not math.isfinite(args.material_scale) or args.material_scale <= 0 or (
            args.friction is not None and (not math.isfinite(args.friction) or args.friction < 0)):
        parser.error('Finite positive material scale and finite nonnegative friction required')
    if not .12 <= args.minimum_volume_ratio <= 1.:
        parser.error('Minimum volume ratio must be in [.12, 1]')

    from wp_vbd.newton_source import activate_newton_source, newton_revision
    activate_newton_source()
    import newton
    import torch
    import warp as wp
    from wp_vbd.franka_reference_data import digest, load_reference, rebuild, tensors
    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.reference_mimic_relaxation import ReferenceMimicRelaxation

    ownership = claim_cuda(args.device, ROOT)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    torch.set_num_threads(1)
    _, teacher_states = load_reference(args.teacher, wp, newton, args.device)
    with np.load(args.teacher, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata']))
        static = {key: archive[key] for key in archive.files if key not in (*teacher_states, 'metadata')}
    del teacher_states
    teacher = metadata['source_run']
    dt = teacher['physical_dt']
    frame_stride = round(teacher['frame_dt'] / dt)
    if abs(frame_stride * dt - teacher['frame_dt']) > 1e-12:
        raise ValueError('Native VBD steps must exactly divide the recorded command interval')
    revision = newton_revision()
    sources = {split: source(path, teacher, revision, args.horizon_frames, digest,
                             allow_failed_prefix=split=='training' and args.allow_failed_training_prefix) for split, path in (
        ('training', args.training_recording), ('development', args.development_recording))}
    if sources['training'][-1] == sources['development'][-1]:
        raise ValueError('Development clips must come from a separate model trajectory')
    example, scene = rebuild(teacher, static, wp, newton, args.device)
    model = example.model
    configuration = teacher['solver_configuration']
    policy = teacher['solver_parameters']
    static_metadata = {k: v for k,v in metadata.items()
                       if k not in ('source_run', 'source_recording', 'source_trajectory_sha256', 'source_review_sha256')}
    replay_parameters = {k: teacher[k] for k in (
        'scene', 'physical_parameters', 'physical_dt', 'solver_configuration', 'solver_parameters')}
    if args.material_scale != 1. or args.friction is not None:
        # The same accepted incoming state is an initial condition only.
        # The continuation uses the changed constitutive/contact parameters.
        from wp_vbd.surface_joint_scene import export_model
        material = model.tet_materials.numpy().copy()
        material[:, :2] *= args.material_scale
        if not np.isfinite(material).all() or not (material[:, :2] > 0.).all():
            raise ValueError('Scaled Lamé parameters must remain finite and positive in the native dtype')
        model.tet_materials.assign(material)
        if args.friction is not None:
            model.soft_contact_mu = args.friction
            model.shape_material_mu.fill_(args.friction)
        static.update(source__tet_materials=model.tet_materials.numpy().copy(),
                      source__shape_material_mu=model.shape_material_mu.numpy().copy())
        scene = export_model(model, configuration, teacher['scene'], newton, dt, args.device)
        static.update({key: value.cpu().numpy() for key, value in scene.values.items()})
        static_metadata.pop('source_static_sha256', None)
        replay_parameters['physical_parameters'] = {
            **teacher['physical_parameters'], 'tet_material':material[0].tolist(),
            'friction_override':args.friction if args.friction is not None else teacher['physical_parameters'].get('friction_override'),
            'soft_contact_mu':model.soft_contact_mu, 'shape_friction':model.shape_material_mu.numpy().tolist()}
    projection_period = configuration['iterations'] if policy['offline_reference_mimic_schedule'] == 'final_iteration' else 1
    collision = newton.CollisionPipeline(model, deterministic=True, enable_rigid_soft_full_surface_contact=True)
    contact = collision.contacts()
    joint_q = wp.empty_like(model.joint_q)
    joint_qd = wp.empty_like(model.joint_qd)
    static_rest = static['source__particle_q'].astype(np.float64)[static['source__tet_indices']]
    inverse = np.linalg.inv(static_rest[:, 1:] - static_rest[:, :1])
    follower = np.flatnonzero(model.joint_mimic_joint.numpy() >= 0)[0]
    leader = model.joint_mimic_joint.numpy()[follower]
    q_start = model.joint_q_start.numpy()
    offset, multiplier = model.joint_mimic_coeffs.numpy()[follower]

    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        'status': 'RUNNING', 'schema': 'franka_native_recovery_v1',
        'newton_sha': revision, 'teacher_sha256': digest(args.teacher),
        'native_dt': dt, 'horizon_frames': args.horizon_frames, 'native_vbd_steps': 0,
        'continuation_material_scale': args.material_scale, 'continuation_friction_override': args.friction,
        'requested_minimum_volume_ratio': args.minimum_volume_ratio,
        'scenes': [], 'rejected': [], 'source_trajectory_sha256': {key: value[-1] for key, value in sources.items()},
    }

    def persist():
        path = args.output / 'collection.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)

    def collect(tape, frame):
        solver = newton.solvers.SolverVBD(model, **configuration)
        incoming, outgoing = model.state(), model.state()
        control = model.control(clone_variables=True)
        state_fields = dict(particle_position='particle_q', particle_velocity='particle_qd',
                            body_pose='body_q', body_velocity='body_qd')
        for key, field in state_fields.items():
            getattr(incoming, field).assign(tape[key][frame])
        trajectory = {key: [tape[key][frame].copy()] for key in state_fields}
        newton.eval_ik(model, incoming, joint_q, joint_qd)
        trajectory['joint_position'] = [joint_q.numpy().copy()]
        controls = {key: [] for key in ('input_joint_target_raw', 'input_joint_rate_raw', 'input_joint_effort_raw')}
        zero_rate = control.joint_target_qd.numpy().copy()
        zero_effort = control.joint_f.numpy().copy()
        if np.any(zero_rate) or np.any(zero_effort):
            raise ValueError('Expected the original zero rate and effort channels')
        with ReferenceMimicRelaxation(policy['offline_reference_mimic_relaxation'],
                                      projection_interval=projection_period):
            for index in range(args.horizon_frames):
                target = tape['joint_target'][frame + index + 1]
                control.joint_target_q.assign(target)
                for _ in range(frame_stride):
                    incoming.clear_forces()
                    collision.collide(incoming, contact)
                    solver.step(incoming, outgoing, control, contact, dt)
                    report['native_vbd_steps'] += 1
                    incoming, outgoing = outgoing, incoming
                    newton.eval_ik(model, incoming, joint_q, joint_qd)
                    trajectory['joint_position'].append(joint_q.numpy().copy())
                    for key, field in state_fields.items():
                        value = getattr(incoming, field).numpy().copy()
                        if not np.isfinite(value).all():
                            raise ValueError(f'Nonfinite native state in {field}')
                        trajectory[key].append(value)
                    for name, value in zip(controls, (target, zero_rate, zero_effort)):
                        controls[name].append(value)
        archive = {key: np.asarray(value) for key, value in (trajectory | controls).items()}
        x = archive['particle_position'].astype(np.float64)[:, static['source__tet_indices']]
        volume = np.linalg.det((x[:, :, 1:] - x[:, :, :1]) @ inverse)
        q = archive['joint_position']
        mimic_error = float(np.abs(q[:, q_start[follower]] - offset - multiplier * q[:, q_start[leader]]).max())
        with torch.no_grad():
            states = tensors(scene, archive, args.device)
            from wp_vbd import math3d as so3
            rotation = so3.log(so3.multiply(states['q'][1:], so3.conjugate(states['q'][:-1]))).norm(dim=-1)
            travel = (states['x'][1:] - states['x'][:-1]).norm(dim=-1) + scene.body_radius * rotation
            maximum_travel = float(travel[:, scene.movable].max())
        if (not np.isfinite(q).all() or volume.min() < args.minimum_volume_ratio or volume.max() > 2.
                or mimic_error > 1e-5 or maximum_travel > .006):
            raise ValueError(f'Unqualified continuation: J={volume.min():.4f}–{volume.max():.4f}, '
                             f'mimic={mimic_error:.2g}, step travel={maximum_travel:.4g} m')
        quality = {
            'initial_minimum_volume_ratio': float(volume[0].min()),
            'minimum_volume_ratio': float(volume.min()),
            'final_minimum_volume_ratio': float(volume[-1].min()),
            'maximum_volume_ratio': float(volume.max()), 'maximum_mimic_error': mimic_error,
            'maximum_native_surface_travel_m': maximum_travel,
        }
        return states, quality

    persist()
    for split, limit in (('training', args.training_per_phase), ('development', args.development_per_phase)):
        tape, minimum, valid, fingerprint = sources[split]
        if not np.array_equal(tape['tets'], static['source__tet_indices']) or not np.array_equal(
                tape['particle_rest'], static['source__particle_q']):
            raise ValueError('Model rollout topology and rest asset must match the native teacher')
        for phase in args.phases:
            selected = []
            for frame in phase_candidates(tape, minimum, valid, phase):
                if any(abs(frame - other) < args.horizon_frames for other in selected):
                    continue
                try:
                    states, quality = collect(tape, frame)
                except ValueError as error:
                    report['rejected'].append(dict(split=split, phase=phase, frame=frame, reason=str(error)))
                    persist()
                    continue
                selected.append(frame)
                name = f'franka_recovery_{split}_{phase}_{frame:03d}'
                path = args.output / (name + '.npz')
                count = len(states['x'])
                provenance = dict(source_model_trajectory_sha256=fingerprint, source_model_frame=frame,
                                  source_model_time_s=float(tape['physical_time'][frame]), phase=phase,
                                  controller_source='Recorded next-frame drive targets, held on the original 60 Hz schedule',
                                  material_scale=args.material_scale, friction_override=args.friction,
                                  qualification=quality)
                clip_metadata = {**static_metadata, 'dt': dt, 'source_run': replay_parameters,
                                 'native_recovery': provenance, 'template_sha256': report['teacher_sha256']}
                np.savez_compressed(path, **static, **{key: value.cpu().numpy() for key, value in states.items()},
                                    metadata=json.dumps(clip_metadata, allow_nan=False))
                digest_value = digest(path)
                proof = dict(status='QUALIFIED_FRANKA_PHYSICAL_SUBSTEP_DATA', output_sha256=digest_value,
                             newton_sha=report['newton_sha'], physical_steps=count - 1, dt=dt,
                             training_admitted=True, scope='Native continuation from one accepted model state',
                             **provenance)
                path.with_suffix('.qualification.json').write_text(json.dumps(proof, indent=2) + '\n')
                report['scenes'].append(dict(dataset_id=name, loader='surface', family='franka_recovery',
                    source='recovery', split=split, path=str(path.resolve()), sha256=digest_value,
                    reference_dt=dt, states=count, **provenance))
                persist()
                print(json.dumps(dict(qualified=len(report['scenes']), clip=name, **quality)), flush=True)
                if len(selected) == limit:
                    break
            if len(selected) != limit:
                report['status'] = 'INSUFFICIENT_QUALIFIED_CLIPS'
                persist()
                raise RuntimeError(f'{split} {phase}: {len(selected)} of {limit} qualified clips')
    report['status'] = 'COMPLETE'
    persist()


if __name__ == '__main__':
    main()
