"""Qualify an authored particle-only self-contact episode with causal inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', required=True)
    parser.add_argument('--tape', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--motion-budget', type=float, default=.04)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError('Preserve reference qualification evidence')
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.self_contact_scene import export_model, authored_full_surface
    from wp_vbd.surface_joint_data import STATIC_FIELDS, JOINT_FIELDS, restore_joint_source

    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    manifest_path = args.tape/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['id'] == args.demo and manifest['status'] == 'PHYSICAL_SUBSTEP_TRACE_READY'
    assert manifest['vbd_instances'] == 1 and manifest['source_sha'] == '25298aea1691e060c86f95e8d2b773c898c006d3'
    capacity=manifest.get('contact_capacity_overrides',{})
    example, configurations, _ = make_example(args.demo, reference=False, preserve_defaults=True,contact_capacity=capacity)
    asset = example.model
    if len(configurations) != 1 or asset.body_count or asset.joint_count:
        raise ValueError('First self trace qualifier explicitly supports particle-only assets')
    configuration = configurations[0][1]
    assert configuration == manifest['solvers'][0]['configuration']
    static_path = args.tape/manifest['static']['path']
    assert hashlib.sha256(static_path.read_bytes()).hexdigest() == manifest['static']['sha256']
    aliases = {'joint_target_q_start': 'joint_q_start'}
    with np.load(static_path, allow_pickle=False) as archive:
        source = {'source__'+name: archive['solver0__model__'+aliases.get(name, name)].copy()
                  for name in dict.fromkeys((*STATIC_FIELDS, *JOINT_FIELDS)) if getattr(asset, name, None) is not None}
        source.update({key.replace('solver0__geometry', 'source_geometry'): archive[key].copy()
                       for key in archive.files if key.startswith('solver0__geometry')})
    roundoff = restore_joint_source(asset, source)
    scene = export_model(asset, configuration, args.demo, newton, example.sim_dt,
                          motion_budget=args.motion_budget, full_surface=authored_full_surface(example))
    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD forbidden during data qualification')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    n = asset.particle_count
    pins = scene.fixed_particle_ids.numpy()
    mobile = scene.movable[:n].numpy()
    trajectory, forces, pin_history, pin_input = [], [], [], []
    previous = None
    calls = 0

    def convert(position, velocity):
        x = np.zeros((scene.n, 3), np.float64)
        x[:n] = position
        v = np.zeros_like(x)
        v[:n] = velocity
        q = np.zeros((scene.n, 4), np.float64)
        q[:, 3] = 1.
        return dict(x=x, q=q, v=v, omega=np.zeros_like(x))

    for data, timing in read_tape(args.tape):
        assert timing['sequence'] == calls and timing['solver_slot'] == 0 and timing['dt'] == example.sim_dt
        assert not timing['observables_requested']
        incoming = (data['input__particle_q'], data['input__particle_qd'])
        output = (data['output__particle_q'], data['output__particle_qd'])
        assert all(np.isfinite(value).all() for value in (*incoming, *output))
        if previous is None:
            trajectory.append(convert(*incoming))
            pin_history.append(incoming[0][pins].astype(float))
        else:
            assert all(np.array_equal(a[mobile], b[mobile]) for a, b in zip(previous, incoming))
        assert np.array_equal(incoming[0][pins], output[0][pins])
        for name, value in data.items():
            if name.startswith('control__') and value.size and np.any(value != 0):
                raise ValueError('Unrepresented nonzero particle activation: '+name)
            if not name.startswith('model_input__'):
                continue
            current = getattr(asset, name.removeprefix('model_input__'), None)
            if current is None:
                if value.size:
                    raise ValueError('Unrepresented model input: '+name)
                continue
            current = current.numpy() if hasattr(current, 'numpy') else np.asarray(current)
            assert np.array_equal(current, value), 'Mutable physical input needs a new explicit channel: '+name
        force = np.zeros((scene.n, 3), np.float64)
        force[:n] = data['input__particle_f']
        assert np.isfinite(force).all()
        forces.append(force)
        pin_input.append(incoming[0][pins].astype(float))
        trajectory.append(convert(*output))
        pin_history.append(output[0][pins].astype(float))
        previous = output
        calls += 1
    assert calls == manifest['physical_vbd_calls'] == manifest['frames_completed']*example.sim_substeps
    assert calls > 2
    example.state_0.particle_q.assign(previous[0])
    example.state_0.particle_qd.assign(previous[1])
    example.sim_time = calls*example.sim_dt
    example.test_final()
    arrays = {name: np.stack([state[name] for state in trajectory]) for name in trajectory[0]}
    arrays.update(history__pin_x_prev=np.asarray(pin_history), history__pin_initialized=np.ones(calls+1, bool),
                  history__joint_angle_prev=np.zeros((calls+1, 0)), input_pin_x=np.asarray(pin_input),
                  input_joint_target=np.zeros((calls, 0, 6)), input_joint_target_rate=np.zeros((calls, 0, 6)),
                  input_joint_effort=np.zeros((calls, 0, 6)), input_force=np.asarray(forces),
                  input_torque=np.zeros((calls, scene.n, 3)))
    metadata = {**scene.metadata, 'teacher_iterations': configuration['iterations'],
                'teacher_frames': manifest['frames_completed'], 'teacher_substeps': calls,
                'reference_final_check': 'PASS', 'native_preserve_defaults': True,
                'newton_sha': manifest['source_sha'], 'source_field_aliases': aliases,
                'source_trace_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                'source_soft_material': {name: getattr(asset, name) for name in ('soft_contact_ke', 'soft_contact_kd', 'soft_contact_mu')},
                'teacher_target': 'Authored finite-budget states; no converged-teacher claim. New reciprocal EE topology and independent path geometry are explicit research model choices, not hidden source equivalence.'}
    if capacity:metadata['reference_contact_capacity_overrides']=capacity
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **{key: value.numpy() for key, value in scene.values.items()},
                        **{'joint__'+key: value.numpy() for key, value in vars(scene.joint_spec).items()},
                        **source, **arrays, metadata=np.asarray(json.dumps(metadata)))
    report = {'status': 'SELF_CONTACT_TEACHER_DATA_QUALIFIED', 'demo': args.demo,
              'path': str(args.output), 'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
              'teacher_frames': manifest['frames_completed'], 'teacher_substeps': calls,
              'teacher_iterations': configuration['iterations'], 'source_final_check': 'PASS',
              'particle_count': n, 'body_count': 0, 'static_source_roundoff_restored': roundoff,
              'authored_shape_full_surface': scene.metadata['self_shape_full_surface'],
              'source_manifest_sha256': metadata['source_trace_manifest_sha256'],
              'chunk_hashes_verified': True, 'native_mobile_continuity_bitexact': True,
              'accepted_history_and_force_pin_inputs_explicit': True,
              'initial_pin_history_initialized_before_first_command': True,
              'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Original full trace, causal state/input schema and final check only. No candidate or neural convergence qualification and no selected optimizer admission. Loaded self-contact coverage must be audited separately.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
