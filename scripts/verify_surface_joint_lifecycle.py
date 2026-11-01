"""Composite elastic/contact/joint physics, restart and native rollback checks."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu'); parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--short', action='store_true', help='One authored asset and restart/rollback only; parameter sweep and custom history fixture are CPU checks')
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd import surface_joint_system as physics
    from wp_vbd.data import State
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.rigid_contact_system import ContactMetric
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    checkpoint = ROOT/'checkpoints/shared_mixed_bag_v36/shared_strict.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
    network = MixedSolver(stored['config']['model']).to(args.device).eval(); network.load_state_dict(stored['model'])
    names = ('particle_q', 'particle_qd', 'body_q', 'body_qd')
    def snapshot(native): return {key: getattr(native, key).numpy().copy() for key in names}
    def restored(model, value):
        native = model.state()
        for key in names: getattr(native, key).assign(value[key])
        return native
    def construct(model, configuration, native, dt, history=None, steps=0):
        scene = export_model(model, configuration, 'research.surface_joint_lifecycle', newton, dt, args.device)
        assert scene.n == model.particle_count+model.body_count+1 and not len(scene.joints)
        solver = SurfaceJointExampleSolver(network, scene, dt, wp, newton, model, native)
        if history is not None: solver.history = {key: value.clone() for key, value in history.items()}
        solver.steps = steps
        return solver
    def advance(model, solver, native, control, count):
        output = model.state()
        for _ in range(count):
            native.clear_forces(); solver.step(native, output, control, None, solver.dt); native, output = output, native
        return native
    def native_changes(a, b):
        return {key: float(np.abs(a[key]-b[key]).max(initial=0.)) for key in names}
    results = []
    identifiers = ('vbd.example_vbd_gripper_soft_triangle',) if args.short else ('vbd.example_vbd_gripper_soft_triangle', 'vbd.example_vbd_gripper_soft_grid')
    for identifier in identifiers:
        example, solvers, _ = make_example(identifier, reference=False, preserve_defaults=True)
        model = example.model; configuration = solvers[0][1]; dt = example.sim_dt
        example._advance_waypoint()
        initial = snapshot(example.state_0)
        solver = construct(model, configuration, example.state_0, dt)
        current = advance(model, solver, restored(model, initial), example.control, 4)
        saved = snapshot(current); history = {key: value.clone() for key, value in solver.history.items()}
        current = advance(model, solver, current, example.control, 4)
        final = snapshot(current); final_history = {key: value.clone() for key, value in solver.history.items()}
        again = construct(model, configuration, restored(model, saved), dt, history, 4)
        resumed = advance(model, again, restored(model, saved), example.control, 4)
        assert all(np.array_equal(final[key], snapshot(resumed)[key]) for key in names)
        assert all(torch.equal(value, again.history[key]) for key, value in final_history.items())
        output = model.state()
        def rejection(label, change, reset, expected_queries, error_type):
            change()
            before = snapshot(output); incoming = snapshot(resumed)
            hist = {key: value.clone() for key, value in again.history.items()}; steps = again.steps; queries = again.oracle.queries
            try: again.step(resumed, output, example.control, None, dt)
            except error_type: pass
            else: raise AssertionError(label+' was accepted')
            assert all(np.array_equal(before[key], snapshot(output)[key]) for key in names)
            assert all(np.array_equal(incoming[key], snapshot(resumed)[key]) for key in names)
            assert again.steps == steps and set(again.history) == set(hist)
            assert all(torch.equal(value, again.history[key]) for key, value in hist.items())
            assert again.oracle.queries == queries+expected_queries
            reset()
            return label
        bad = []
        frame = wp.to_torch(model.joint_X_p).clone()
        bad.append(rejection('changed_joint_frame_before_query', lambda: wp.to_torch(model.joint_X_p).__setitem__((0, 0), frame[0, 0]+.01), lambda: wp.to_torch(model.joint_X_p).copy_(frame), 0, ValueError))
        winding = again.history['joint_angle_prev'].clone()
        bad.append(rejection('missing_winding_before_query', lambda: again.history.pop('joint_angle_prev'), lambda: again.history.__setitem__('joint_angle_prev', winding), 0, ValueError))
        target = wp.to_torch(example.control.joint_target_q).clone()
        bad.append(rejection('nonfinite_control_before_query', lambda: wp.to_torch(example.control.joint_target_q).__setitem__(0, float('nan')), lambda: wp.to_torch(example.control.joint_target_q).copy_(target), 0, ValueError))
        force = wp.to_torch(resumed.particle_f).clone()
        bad.append(rejection('excessive_physical_force_after_query', lambda: wp.to_torch(resumed.particle_f).__setitem__((0, 2), 1e8), lambda: wp.to_torch(resumed.particle_f).copy_(force), 1, RuntimeError))
        changes = {}
        if not args.short:
            baseline_solver = construct(model, configuration, restored(model, initial), dt)
            baseline = snapshot(advance(model, baseline_solver, restored(model, initial), example.control, 8))
            drive = model.joint_target_ke.numpy().copy(); material = model.tri_materials.numpy().copy(); mu = model.soft_contact_mu
            target_np = example.control.joint_target_q.numpy().copy()
            for parameter in ('drive_stiffness', 'drive_target', 'friction', 'elasticity'):
                if parameter == 'drive_stiffness': model.joint_target_ke.assign(drive*0)
                if parameter == 'drive_target':
                    value = target_np.copy(); value[0] += .0001; example.control.joint_target_q.assign(value)
                if parameter == 'friction': model.soft_contact_mu = 0.
                if parameter == 'elasticity':
                    value = material.copy(); value[:, :2] *= 10; model.tri_materials.assign(value)
                variant = construct(model, configuration, restored(model, initial), dt)
                changed = snapshot(advance(model, variant, restored(model, initial), example.control, 8))
                changes[parameter] = native_changes(baseline, changed)
                assert any(value > 0 for value in changes[parameter].values()), parameter
                model.joint_target_ke.assign(drive); model.tri_materials.assign(material); model.soft_contact_mu = mu
                example.control.joint_target_q.assign(target_np)
        results.append({'demo': identifier, 'four_plus_four_step_restart_bitexact': True,
                        'rejections_preserve_input_output_history_and_steps': bad,
                        'native_parameter_response_field_differences': changes})
        print(json.dumps({'demo': identifier, 'status':'PASS'}), flush=True)
    custom = None
    if not args.short:
        builder = newton.ModelBuilder(gravity=(0., 0., 0.))
        for point in ((0., 0., 0.), (.05, 0., 0.), (0., .05, 0.)):
            builder.add_particle(wp.vec3(point), wp.vec3(0.), .001, radius=.003)
        builder.particle_flags[0] = 0
        builder.add_triangle(0, 1, 2, tri_ke=1000., tri_ka=1000., tri_kd=.1)
        body = builder.add_link(xform=wp.transform((.05, 0., .0130001), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=.01)
        hinge = builder.add_joint_revolute(parent=-1, child=body, axis=(0., 0., 1.), parent_xform=wp.transform((.05, 0., .0130001), wp.quat_identity()))
        builder.add_articulation([hinge]); builder.joint_q[0] = 2*np.pi+.2
        builder.color(); asset = builder.finalize(); newton.eval_fk(asset, asset.joint_q, asset.joint_qd, asset)
        native = asset.state(); control = asset.control(); control.joint_f.assign(np.asarray([.0001], np.float32))
        wp.to_torch(native.particle_q)[0, 2] += .0002
        runtime = construct(asset, configuration, native, .001)
        runtime.history['pin_initialized'].fill_(True)
        assert float(runtime.history['joint_angle_prev'][0, 0]) > 2*np.pi
        first_angle = float(runtime.history['joint_angle_prev'][0, 0])
        native = advance(asset, runtime, native, control, 1)
        assert abs(float(wp.to_torch(native.particle_qd)[0, 2])-.2) < 1e-5
        saved = snapshot(native); history = {key:value.clone() for key, value in runtime.history.items()}
        native = advance(asset, runtime, native, control, 3)
        restarted = construct(asset, configuration, restored(asset, saved), .001, history, 1)
        other = advance(asset, restarted, restored(asset, saved), control, 3)
        assert all(np.array_equal(snapshot(native)[key], snapshot(other)[key]) for key in names)
        assert all(torch.equal(value, restarted.history[key]) for key, value in runtime.history.items())
        custom = {'moving_pin_measured_velocity_m_per_s': .2, 'initial_unwrapped_joint_angle': first_angle,
                  'final_unwrapped_joint_angle':float(runtime.history['joint_angle_prev'][0, 0]),
                  'nonempty_pin_and_winding_history_restart_bitexact':True}
    result = {'status':'PASS', 'device':args.device, 'short_scope':args.short, 'results':results, 'custom_history_fixture':custom,
              'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'new_optimizer_updates':0, 'new_training_admissions':0, 'full_vbd_prediction_calls':0,
              'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope':'Composite native history/controls/rollback and parameter checks. Short mode omits the CPU parameter/custom-history checks. No selected training, full gripper task, mesh filter or general CCD claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
