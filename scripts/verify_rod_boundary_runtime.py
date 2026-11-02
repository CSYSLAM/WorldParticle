"""Exercise multi-pin native history, restart and rejection with shared648."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_runtime import RodContactExampleSolver
    from wp_vbd.mixed_solver import MixedSolver

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    _, solvers, _ = make_example('cable.example_cable_initial_rest_pose', reference=False, preserve_defaults=True)
    configuration = solvers[0][1]
    def forbidden(*unused, **kwargs):
        raise AssertionError('Complete VBD forbidden in native multi-boundary tests')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    stored = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    network = MixedSolver(stored['config']['model']).eval()
    network.load_state_dict(stored['model'])
    results = []
    for label, indices in [('two_tip_chain', [0, 11]), ('interior_and_tip_chain', [0, 5, 11])]:
        builder = newton.ModelBuilder(gravity=(0., 0., -9.81))
        points = [wp.vec3(i*.035, .015*np.sin(i*.3), .4+.02*np.cos(i*.2)) for i in range(13)]
        bodies, _ = builder.add_rod(rod=newton.Rod(points, radius=.003), stretch_stiffness=1000.,
                                    bend_stiffness=10., bend_damping=.05, body_frame_origin='start')
        pins = [int(bodies[i]) for i in indices]
        for body in pins:
            builder.body_mass[body] = builder.body_inv_mass[body] = 0.
            builder.body_inertia[body] = builder.body_inv_inertia[body] = wp.mat33(0.)
        builder.add_ground_plane()
        builder.color()
        model = builder.finalize()
        initial_pose = model.body_q.numpy().copy()
        def runtime(native):
            scene = export_model(model, configuration, label, newton, .001, 'cpu')
            return RodContactExampleSolver(network, scene, native, .001, wp, newton, model)
        def snapshot(native):
            return {name: getattr(native, name).numpy().copy() for name in ('body_q', 'body_qd', 'body_f')}
        def command(native, index):
            value = initial_pose[pins].copy()
            value[:, 2] += index*2e-5*np.arange(1, len(pins)+1)
            pose = native.body_q.numpy().copy()
            pose[pins] = value
            native.body_q.assign(pose)
            return value
        uninterrupted = model.state()
        first = runtime(uninterrupted)
        max_fixed_error = 0.
        loaded_rows = []
        restart_native = None
        restart_history = None
        for index in range(1, 5):
            wanted = command(uninterrupted, index)
            output = model.state()
            first.step(uninterrupted, output, model.control(), None, .001)
            max_fixed_error = max(max_fixed_error, float(np.max(np.abs(output.body_q.numpy()[pins]-wanted))))
            loaded_rows.append(first.last_diagnostic['rod_rows_with_nonzero_wrench'])
            uninterrupted = output
            if index == 2:
                restart_native = model.state()
                for name, value in snapshot(output).items():
                    getattr(restart_native, name).assign(value)
                restart_history = {key: value.clone() for key, value in first.history.items()}
        second = runtime(restart_native)
        second.history = restart_history
        second.steps = 2
        for index in range(3, 5):
            command(restart_native, index)
            output = model.state()
            second.step(restart_native, output, model.control(), None, .001)
            restart_native = output
        assert max_fixed_error == 0.
        assert all(np.array_equal(snapshot(uninterrupted)[key], snapshot(restart_native)[key]) for key in snapshot(uninterrupted))
        assert first.history.keys() == second.history.keys()
        assert all(torch.equal(first.history[key], second.history[key]) for key in first.history)
        assert any(loaded_rows), 'The multi-boundary rod fixture must carry material load'
        pose = restart_native.body_q.numpy().copy()
        pose[pins[-1], 2] += 1.
        restart_native.body_q.assign(pose)
        output = model.state()
        before_output = snapshot(output)
        before_history = {key: value.clone() for key, value in second.history.items()}
        before_steps = second.steps
        try:
            second.step(restart_native, output, model.control(), None, .001)
        except RuntimeError as error:
            rejection = str(error)
        else:
            raise AssertionError('An oversized prescribed command must be rejected')
        assert second.steps == before_steps
        assert all(np.array_equal(snapshot(output)[key], value) for key, value in before_output.items())
        assert all(torch.equal(second.history[key], value) for key, value in before_history.items())
        row = {'fixture': label, 'native_steps': 4, 'boundary_plans': len(first.scene.rod_boundary_plans),
               'fixed_pose_max_error': max_fixed_error, 'rod_rows_with_nonzero_wrench': loaded_rows,
               'restart_2_plus_2_native_and_history_bitexact': True,
               'oversized_command_rejected_without_output_history_or_clock_commit': True, 'rejection': rejection}
        results.append(row)
        print(json.dumps(row), flush=True)
    result = {'status': 'PASS', 'device': 'cpu', 'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'active_neural_parameters': sum(p.numel() for name, p in network.named_parameters() if name.startswith('protected_response.')),
              'results': results, 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'module_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'scope': 'Small authored multi-pin fixtures with the actual shared648 network. Material modes and causal native lifecycle only; original remaining demos still need contact history/other operators, complete data qualification and full task evaluation.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
