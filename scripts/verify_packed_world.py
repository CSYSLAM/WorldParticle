"""Verify native world filtering, independent gravity and ownership guards."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu'); parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.general_joint_scene import export_model
    from wp_vbd.general_joint_runtime import JointExampleSolver
    from wp_vbd.mixed_solver import MixedSolver
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    config = {key: value.default for key, value in inspect.signature(newton.solvers.SolverVBD).parameters.items() if key not in ('model', 'collision_pipeline')}
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in world verification')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    builder = newton.ModelBuilder(gravity=(0., 0., -9.81))
    def body(position):
        b = builder.add_link(xform=wp.transform(position, wp.quat_identity()))
        builder.add_shape_box(b, hx=.1, hy=.1, hz=.1)
        joint = builder.add_joint_free(b); builder.add_articulation([joint]); return b
    builder.begin_world(gravity=(0., 0., -2.)); first = body((0., 0., 2.)); builder.end_world()
    builder.begin_world(gravity=(0., 0., -7.)); second = body((0., 0., 2.)); builder.end_world()
    global_body = body((5., 0., 2.)); builder.color(); asset = builder.finalize()
    newton.eval_fk(asset, asset.joint_q, asset.joint_qd, asset)
    dt = .01
    try: export_model(asset, config, 'research.two_worlds', newton, dt, args.device)
    except ValueError as error: assert str(error) == 'Packed multi-world state is not implemented'
    else: raise AssertionError('Packed ownership must require an explicit contract')
    scene = export_model(asset, config, 'research.two_worlds', newton, dt, args.device, packed_worlds=True)
    assert np.array_equal(asset.body_world.numpy(), [0, 1, -1])
    expected = asset.gravity.numpy()[asset.body_world.numpy()]
    np.testing.assert_array_equal(scene.gravity[:3].cpu().numpy(), expected)
    assert not bool(scene.gravity[-1].any())
    checkpoint = ROOT / 'checkpoints/shared_joint_batch_v31/shared_strict.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
    network = MixedSolver(stored['config']['model']).to(args.device).eval(); network.load_state_dict(stored['model'])
    runtime = JointExampleSolver(network, scene, scene.initial_state(asset, wp), dt, wp, newton, asset)
    control = asset.control(); native = asset.state(); other = asset.state()
    before = native.body_q.numpy().copy(); native.clear_forces(); runtime.step(native, other, control, None, dt)
    assert len(scene.candidates.owners) == 0, 'Coincident bodies in distinct worlds must not collide'
    np.testing.assert_allclose(other.body_qd.numpy()[:, :3], dt * expected, atol=2e-6, rtol=0)
    np.testing.assert_allclose(other.body_q.numpy()[:, :3], before[:, :3] + dt**2 * expected, atol=3e-7, rtol=0)
    assert len({int(scene.interaction_id[i]) for i in (first, second, global_body)}) == 3
    native, other = other, native
    changed = np.asarray([[3., 0., 0.], [0., 5., 0.], [-4., 0., 0.]], np.float32)
    asset.gravity.assign(changed); old_velocity = native.body_qd.numpy()[:, :3].copy()
    native.clear_forces(); runtime.step(native, other, control, None, dt)
    expected_changed = changed[asset.body_world.numpy()]
    np.testing.assert_allclose(other.body_qd.numpy()[:, :3] - old_velocity, dt * expected_changed, atol=2e-6, rtol=0)
    native, other = other, native
    def rejected(mutate, restore):
        pose = other.body_q.numpy().copy(); velocity = other.body_qd.numpy().copy()
        history = {key: value.clone() for key, value in runtime.history.items()}
        steps = runtime.steps; queries = runtime.oracle.queries; mutate()
        try:
            try: runtime.step(native, other, control, None, dt)
            except ValueError: pass
            else: raise AssertionError('Ownership or invalid gravity change must reject')
            assert runtime.steps == steps and runtime.oracle.queries == queries
            assert np.array_equal(pose, other.body_q.numpy()) and np.array_equal(velocity, other.body_qd.numpy())
            assert all(torch.equal(value, runtime.history[key]) for key, value in history.items())
        finally: restore()
    for name in ('body_world', 'shape_world'):
        array = getattr(asset, name); saved = array.numpy().copy(); invalid = saved.copy(); invalid[0] = 1
        rejected(lambda: array.assign(invalid), lambda: array.assign(saved))
    original_gravity = asset.gravity; bad = changed.copy(); bad[0, 0] = np.nan
    rejected(lambda: asset.gravity.assign(bad), lambda: asset.gravity.assign(changed))
    def wrong_layout(): asset.gravity = wp.array(np.zeros((4, 3), np.float32), dtype=wp.vec3)
    rejected(wrong_layout, lambda: setattr(asset, 'gravity', original_gravity))
    result = {'status': 'PASS', 'device': args.device, 'coincident_distinct_worlds_have_no_contacts': True, 'global_minus_one_gravity_slot_correct': True, 'independent_gravity_changes_native_motion': True, 'body_and_shape_world_mutation_rejects_before_query': True, 'nonfinite_and_changed_layout_gravity_rejects_before_query': True, 'rejection_preserves_output_velocity_history_and_steps': True, 'explicit_contract_required': True, 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0, 'source_sha256': {name: hashlib.sha256((ROOT / 'src/wp_vbd' / name).read_bytes()).hexdigest() for name in ('packed_world.py', 'general_joint_scene.py', 'general_joint_runtime.py')}, 'scope': 'Controlled native worlds and free bodies; no full URDF behavior, selected URDF training or realtime claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True); args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
