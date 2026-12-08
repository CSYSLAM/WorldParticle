"""Record native VBD labels from accepted model-owned rigid contact states."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-starts', type=int, nargs='+', required=True)
    parser.add_argument('--development-starts', type=int, nargs='+', required=True)
    parser.add_argument('--steps', type=int, default=18)
    parser.add_argument('--native-strides', type=int, nargs='+', default=[1],
                        help='Teacher strides to supervise at different inference intervals')
    args = parser.parse_args()
    entries = [(i, 'training') for i in args.train_starts] + [(i, 'development') for i in args.development_starts]
    starts = sorted(i for i, _ in entries)
    strides = sorted(set(args.native_strides))
    if (args.steps < 6 or starts[0] < 0 or strides[0] < 1
            or args.steps < 2 * strides[-1] or len(set(starts)) != len(starts)):
        parser.error('Unique starts and positive strides within the native continuation required')

    from wp_vbd.newton_source import activate_newton_source, newton_revision
    activate_newton_source()
    import newton
    import numpy as np
    import torch
    import warp as wp
    from wp_vbd import math3d as so3
    from wp_vbd.official import make_example
    from wp_vbd.rigid_contact_scene import export_model

    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    run = json.loads(args.recording.read_text())
    revision = newton_revision()
    if (run['full_vbd_calls'] or run['trajectory_files_read'] or not run['implementation_unchanged_during_run']
            or run.get('newton_source', {}).get('revision', revision) != revision
            or any(value is not None for value in run['applied_parameters'].values())):
        raise ValueError('Independent model recording with the original contact parameters required')
    source = Path(run['trajectory']['path'])
    if digest(source) != run['trajectory']['sha256'] or starts[-1] > run['trajectory']['physical_substeps']:
        raise ValueError('Source recording does not contain the requested accepted states')
    with np.load(source, allow_pickle=False) as tape:
        if 'physical_time' in tape:
            raise ValueError('This recovery collector requires a fixed-step source recording')
        states = {name: torch.from_numpy(tape[name]).double() for name in ('x', 'q', 'v', 'omega')}
    identifier = run['demo']
    args.output.mkdir(parents=True)
    scene_rows = []
    for first, split in entries:
        example, configs, _ = make_example(identifier, reference=True)
        model, dt = example.model, example.sim_dt
        solver, configuration = configs[0]
        static, metadata = export_model(model, configuration, identifier, newton, dt)
        original_substeps = run.get('original_substeps_per_frame')
        model_substeps = run.get('substeps_per_frame')
        same_display_time = (original_substeps is not None and model_substeps is not None
                             and math.isclose(dt * original_substeps, run['dt'] * model_substeps, rel_tol=1e-12))
        if ((dt != run['dt'] and not same_display_time) or configuration != run['solver_configuration']
                or metadata['contact_alpha'] or model.body_count != states['x'].shape[1]):
            raise ValueError('Native recovery scene must match the original stateless asset')
        if any((b - a) * run['dt'] + 1e-12 < args.steps * dt for a, b in zip(starts, starts[1:])):
            raise ValueError('Training and development require disjoint source windows')
        incoming, outgoing = model.state(), model.state()
        x, q, v, omega = [states[name][first] for name in ('x', 'q', 'v', 'omega')]
        com = torch.from_numpy(static['body_com']).double()
        origin = x - so3.rotate(q, com)
        wp.to_torch(incoming.body_q).copy_(torch.cat((origin, q), -1))
        wp.to_torch(incoming.body_qd).copy_(torch.cat((v, omega), -1))
        poses, rates, counts, forces = [], [], [], []

        def save_state(state):
            poses.append(wp.to_torch(state.body_q).double())
            rates.append(wp.to_torch(state.body_qd).double())

        save_state(incoming)
        for _ in range(args.steps):
            incoming.clear_forces()
            example.collision_pipeline.collide(incoming, example.contacts)
            count = int(wp.to_torch(example.contacts.rigid_contact_count)[0])
            if not 0 <= count < len(example.contacts.rigid_contact_shape0):
                raise ValueError('Native rigid witness stream exceeded capacity')
            counts.append(count)
            forces.append(wp.to_torch(incoming.body_f).double())
            solver.step(incoming, outgoing, example.control, example.contacts, dt)
            incoming, outgoing = outgoing, incoming
            save_state(incoming)
        example.viewer.close()
        pose, rate = torch.stack(poses), torch.stack(rates)
        quaternion = so3.normalize(pose[..., 3:])
        position = pose[..., :3] + so3.rotate(quaternion, com)
        position_error = float((position[0] - x).norm(dim=-1).amax())
        maximum_speed = float(rate[..., :3].norm(dim=-1).amax())
        maximum_surface = float((rate[..., :3].norm(dim=-1) +
                                 torch.from_numpy(static['body_radius']) * rate[..., 3:].norm(dim=-1)).amax())
        if (not torch.isfinite(pose).all() or not torch.isfinite(rate).all() or not max(counts)
                or position_error > 1e-6 or maximum_surface > 25.):
            raise ValueError(f'Native recovery failed finite-state/contact checks at source step {first}')
        qualified = dict(status='PASS', native_steps=args.steps, maximum_contact_count=max(counts),
                         maximum_surface_speed_m_s=maximum_surface, position_restore_error_m=position_error)
        name = identifier.split('.')[-1].removeprefix('example_')
        dataset = f'{name}_owned_{first:05}'
        metadata.update(recovery_schema='own_state_rigid_recovery_v1', recovery_qualification=qualified,
                        reference_final_check='NOT_APPLICABLE_TO_RECOVERY', newton_sha=revision,
                        source_recording_sha256=digest(args.recording), source_trajectory_sha256=digest(source),
                        source_start_step=first, source_dt=run['dt'], teacher_substeps=args.steps)
        path = args.output / f'{dataset}.npz'
        np.savez_compressed(path, **static, x=position.numpy(), q=quaternion.numpy(),
                            v=rate[..., :3].numpy(), omega=rate[..., 3:].numpy(),
                            force=torch.stack(forces).numpy(), source_contact_count=np.asarray(counts),
                            metadata=json.dumps(metadata))
        windows = [dict(segment=0, phase_bin=0, start=i, start_time=i*dt,
                        endpoint_indices=[i+stride, i+2*stride],
                        endpoint_times=[(i+stride)*dt, (i+2*stride)*dt],
                        durations=[dt*stride, dt*stride], teacher_durations=[dt]*(2*stride))
                   for stride in strides for i in range(0, args.steps-2*stride+1, 2*stride)]
        scene_rows.append(dict(dataset_id=dataset, demo=identifier, family='rigid_recovery', loader='rigid',
                               cache_split=split, path=str(path.resolve()), sha256=digest(path),
                               reference_dt=dt, multirate={split: {'windows': windows}},
                               native_vbd_steps=args.steps, maximum_speed_m_s=maximum_speed,
                               source_start_step=first, recovery_qualification=qualified))
        print(json.dumps(dict(dataset=dataset, split=split, **qualified)), flush=True)
    manifest = dict(schema='own_state_rigid_recovery_v1', status='COMPLETE', newton_sha=revision,
                    native_vbd_steps=len(entries)*args.steps, scenes=scene_rows)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
