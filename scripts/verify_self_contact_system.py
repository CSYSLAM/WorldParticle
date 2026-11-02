"""Loaded shared-network self-contact physics, gradients and native history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd import self_contact_system as physics
    from wp_vbd.data import State
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.official import make_example
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.self_contact_scene import export_model

    torch.set_num_threads(1)
    torch.manual_seed(58)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    _, configurations, _ = make_example('cloth.example_cloth_bending', reference=False, preserve_defaults=True)
    configuration = {**configurations[0][1], 'particle_self_contact_margin': .05,
                     'particle_self_contact_gap': .05}

    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD construction and step forbidden during shared self verification')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    builder = newton.ModelBuilder()
    for index, position in enumerate(((0., 0., .6), (.03, .02, .63))):
        builder.add_cloth_grid(pos=position, rot=wp.quat_identity(), vel=(.02*index, 0., 0.),
                               dim_x=2, dim_y=2, cell_x=.1, cell_y=.1, mass=.01,
                               tri_ke=50., tri_ka=50., tri_kd=5., edge_ke=10., edge_kd=10., fix_left=True)
    builder.add_ground_plane()
    asset = builder.finalize(device='cpu')
    asset.soft_contact_ke, asset.soft_contact_kd, asset.soft_contact_mu = 100., 2., .5
    dt = 1/600
    checkpoint = ROOT/'checkpoints/shared_rod_memory_v54/shared_strict.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model = MixedSolver({**stored['config']['model'], 'particle_self_contact_v58': True}).eval()
    model.load_state_dict(stored['model'])
    parameter_names = []
    for name, parameter in model.named_parameters():
        enabled = name.startswith('protected_response.coarse_response.') or name.endswith('relation_kind.weight')
        parameter.requires_grad_(enabled)
        if enabled:
            parameter_names.append(name)
    scene = export_model(asset, configuration, None, newton, dt, motion_budget=.01)
    native = asset.state()
    runtime = SelfContactExampleSolver(model, scene, dt, wp, newton, asset, native)
    initial_history={key:value.clone() for key,value in runtime.history.items()}
    runtime.rebuild_bvh(native)
    assert runtime.source_bvh_rebuild_requests==1 and runtime.steps==runtime.oracle.queries==0
    assert all(torch.equal(value,runtime.history[key]) for key,value in initial_history.items())
    start = runtime.read(native)
    candidates = runtime.oracle.query(start)
    scene.candidates, scene.candidate_kind, scene.geometry_oracle = candidates, candidates.relation_kind, runtime.oracle
    scene.use_exact_inertia, scene.predictive_contact_metric = True, True
    tx, tq = predictor(scene, start, dt)
    context = physics.begin(scene, start, candidates, dt)
    perturb = torch.randn_like(start.x)*1e-6*scene.movable[None, :, None]
    current = State(start.x+perturb, start.q, start.v, start.omega, start.history)
    residual, metric, frozen = physics.system(scene, current, start, tx, tq, context)
    delta = torch.zeros_like(start.x, requires_grad=True)
    trial = State(current.x+delta, current.q, current.v, current.omega, current.history)
    gradient = torch.autograd.grad(physics.merit(scene, trial, start, tx, tq, context, frozen).sum(), delta)[0]
    derivative_error = float((gradient*scene.dof[..., :3]-residual[..., :3]).abs().max())
    assert derivative_error < 1e-8
    a = torch.randn(1, scene.n, 6, 1, dtype=torch.float64)*scene.dof[None, :, :, None]
    b = torch.randn_like(a)*scene.dof[None, :, :, None]
    ha, hb = metric(a), metric(b)
    symmetry = float(((a*hb).sum()-(b*ha).sum()).abs()/max(float(a.norm()*hb.norm()), 1.))
    assert symmetry < 1e-12 and float((a*ha).sum()) > 0
    first, d1 = model(scene, start, dt)
    assert bool(d1['accepted'].all()), d1['iterations']
    assert all(value > 0 for value in d1['active_self_rows_by_kind'].values())
    # The same real fixed boundary input is supplied again; accepted history
    # remains causal. Requery only detached geometry, not a future target.
    candidates = runtime.oracle.query(first)
    scene.candidates, scene.candidate_kind = candidates, candidates.relation_kind
    second, d2 = model(scene, first, dt)
    assert bool(d2['accepted'].all()), d2['iterations']
    objective = (second.x[:, scene.movable]-start.x[:, scene.movable]).square().sum()/scene.length**2
    objective.backward()
    grads = {name: float(parameter.grad.norm()) for name, parameter in model.named_parameters() if parameter.requires_grad and parameter.grad is not None}
    assert grads and all(np.isfinite(value) for value in grads.values())
    head = sum(value for name, value in grads.items() if 'coarse_response' in name)
    assert head > 0
    embedding = {}
    for name, parameter in model.named_parameters():
        if name.endswith('relation_kind.weight') and parameter.grad is not None:
            embedding[name] = {str(kind): float(parameter.grad[kind].norm()) for kind in (9, 10)}
    assert embedding and all(all(value > 0 for value in kinds.values()) for kinds in embedding.values())
    for parameter in model.parameters():
        parameter.grad = None
    output = asset.state()
    native.clear_forces()
    runtime.step(native, output, asset.control(), None, dt)
    assert runtime.steps == 1
    accepted = runtime.read(output)
    positions = accepted.x.clone()
    history = {key: value.clone() for key, value in runtime.history.items()}
    assert all(torch.equal(history[key], first.history[key].detach()) for key in history)
    # Rebuild the geometry/query owner and resume solely from accepted native
    # state plus explicit history. The next step must replay exactly.
    restarted_scene = export_model(asset, configuration, None, newton, dt, motion_budget=.01)
    restarted = SelfContactExampleSolver(model, restarted_scene, dt, wp, newton, asset, output)
    restarted.history = {key: value.clone() for key, value in history.items()}
    restarted.steps = runtime.steps
    out_a, out_b = asset.state(), asset.state()
    output.clear_forces()
    runtime.step(output, out_a, None, None, dt)
    restarted.step(output, out_b, None, None, dt)
    assert np.array_equal(out_a.particle_q.numpy(), out_b.particle_q.numpy())
    assert np.array_equal(out_a.particle_qd.numpy(), out_b.particle_qd.numpy())
    assert all(torch.equal(value, restarted.history[key]) for key, value in runtime.history.items())
    before_output = out_b.particle_q.numpy().copy()
    before_history = {key: value.clone() for key, value in runtime.history.items()}
    old_steps = runtime.steps
    out_a.particle_f.assign(np.full((asset.particle_count, 3), 1e12, dtype=np.float32))
    try:
        runtime.step(out_a, out_b, None, None, dt)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Out-of-envelope physical predictor was accepted')
    assert runtime.steps == old_steps and np.array_equal(before_output, out_b.particle_q.numpy())
    assert all(torch.equal(value, runtime.history[key]) for key, value in before_history.items())
    # A first-step imposed pin command also starts at its actual initialized
    # accepted position; no zero-clock bypass of the self path is permitted.
    pin_runtime = SelfContactExampleSolver(model, export_model(asset, configuration, None, newton, dt, motion_budget=.01),
                                            dt, wp, newton, asset, native)
    bad_pin = asset.state()
    pin_pos = bad_pin.particle_q.numpy()
    pin_pos[int(scene.fixed_particle_ids[0]), 2] += .03
    bad_pin.particle_q.assign(pin_pos)
    try:
        pin_runtime.step(bad_pin, out_b, None, None, dt)
    except ValueError:
        pass
    else:
        raise AssertionError('First-step out-of-envelope prescribed pin was accepted')
    activation = asset.control()
    activation.tri_activations.assign(np.ones(activation.tri_activations.shape, dtype=np.float32))
    before = out_b.particle_q.numpy().copy()
    try:
        pin_runtime.step(native, out_b, activation, None, dt)
    except ValueError as error:
        assert 'tri_activations' in str(error)
    else:
        raise AssertionError('Unrepresented nonzero material activation was accepted')
    assert pin_runtime.steps == 0 and np.array_equal(before, out_b.particle_q.numpy())
    result = {
        'status': 'PASS', 'device': 'cpu', 'fixture': 'two_pinned_Newton_cloths_18_particles',
        'contract': scene.metadata['contract'], 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'complete_mobile_merit_residual_derivative_max_error': derivative_error,
        'matrix_free_metric_symmetry_relative_error': symmetry,
        'positive_metric_energy_probe': float((a*ha).sum()),
        'first_loaded_self_rows': d1['active_self_rows_by_kind'], 'second_loaded_self_rows': d2['active_self_rows_by_kind'],
        'two_hop_objective': float(objective.detach()), 'shared_head_gradient_norm_sum': head,
        'existing_relation_embedding_gradients': embedding,
        'native_two_steps_restart_state_and_history_bitexact': True,
        'native_failed_predictor_output_history_clock_rollback': True,
        'first_step_imposed_pin_motion_envelope_checked': True,
        'authored_BVH_refresh_hint_advances_no_physics_or_history': True,
        'nonzero_unrepresented_material_activation_rejected_before_prediction': True,
        'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
        'implementation_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT/'src/wp_vbd').glob('*.py')},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Actual shared weights, complete physics derivative/positive operator, two functional predictions with loaded VF/EE gradients and causal native restart/rollback. No optimizer step, full official episode, selected self training or realtime claim.',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'implementation_sha256'}, indent=2))


if __name__ == '__main__':
    main()
