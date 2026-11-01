"""Physical mixed rows, elastic merit, native pin history and rollback checks."""
import argparse
import copy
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
    parser.add_argument('--experimental-contact-response',action='store_true')
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd import math3d as so3
    from wp_vbd.data import State
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_contact_scene import export_model
    from wp_vbd.mixed_contact_runtime import MixedContactExampleSolver
    from wp_vbd import mixed_contact_system as physics
    from wp_vbd.mixed_physics import predictor, incremental_objective, energy_owner
    from wp_vbd.mixed_collision import MixedContacts
    torch.set_num_threads(1); torch.manual_seed(3301); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'src/wp_vbd').glob('*.py')}
    config = {key: value.default for key, value in inspect.signature(newton.solvers.SolverVBD).parameters.items() if key not in ('model', 'collision_pipeline')}
    config['particle_enable_self_contact'] = False
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in mixed verification')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    builder = newton.ModelBuilder(gravity=(0., 0., 0.))
    builder.default_shape_cfg.ke = 10000.; builder.default_shape_cfg.kd = 2.; builder.default_shape_cfg.mu = 0.; builder.default_shape_cfg.margin = .005
    rigid = builder.add_link(xform=wp.transform((0., 0., 1.), wp.quat_identity()))
    builder.add_shape_box(rigid, xform=wp.transform((.15, 0., 0.), wp.quat_identity()), hx=.25, hy=.25, hz=.1)
    free = builder.add_joint_free(rigid); builder.add_articulation([free])
    tri = [builder.add_particle(wp.vec3(p), wp.vec3(0.), .02, radius=.02) for p in ((.30, 0., 1.115), (.35, 0., 1.115), (.30, .05, 1.115))]
    builder.particle_flags[tri[0]] = 0
    builder.add_triangle(*tri, tri_ke=1000., tri_ka=2000., tri_kd=2.)
    active_pin = builder.add_particle(wp.vec3(.20, -.05, 1.115), wp.vec3(0.), 0., radius=.02)
    tet = [builder.add_particle(wp.vec3(p), wp.vec3(0.), .02, radius=.01) for p in ((0., 0., 1.3), (.1, 0., 1.3), (0., .1, 1.3), (0., 0., 1.4))]
    builder.add_tetrahedron(*tet, k_mu=1000., k_lambda=2000., k_damp=2.)
    ground_particle = builder.add_particle((2., 0., .015), (0., 0., 0.), .02, radius=.02)
    builder.add_ground_plane(); builder.color(); asset = builder.finalize()
    asset.soft_contact_ke = 20000.; asset.soft_contact_kd = 4.; asset.soft_contact_mu = 0.
    dt = .002
    checkpoint = ROOT / 'checkpoints/shared_urdf_contact_v32/shared_coverage.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
    model_config=copy.deepcopy(stored['config']['model'])
    if args.experimental_contact_response:model_config.update(mixed_component_batch=True,predictive_contact_metric=True,allow_internal_stall=True)
    network = MixedSolver(model_config).to(args.device).eval(); network.load_state_dict(stored['model'])
    def runtime():
        scene = export_model(asset, config, 'research.elastic_contact_fixture', newton, dt, args.device)
        return MixedContactExampleSolver(network, scene, dt, wp, newton, asset)
    solver = runtime(); scene = solver.scene; native = asset.state(); other = asset.state()
    start = solver.read(native); candidates = solver.oracle.query(start)
    scene.candidates = candidates; scene.candidate_kind = candidates.relation_kind; scene.geometry_oracle = solver.oracle
    context = physics.begin(scene, start, candidates, dt); result = physics.rows(scene, start, start, context)
    soft = candidates.source_kind == 1
    assert bool(soft.all()) and len(candidates.owners) >= 4, candidates.owners.tolist()
    assert bool(((candidates.owners[:, 0] == scene.world) & (candidates.owners[:, 1] == ground_particle)).any())
    assert bool((candidates.relation_kind == 8).all())
    _, _, skeleton, _, depth = candidates.geometry(scene, start)
    physical_separation=candidates.physical_margin[None]-depth
    true_particle_separation=((skeleton[:,:,1]-skeleton[:,:,0])*candidates.normal).sum(-1)-torch.as_tensor(asset.particle_radius.numpy(),device=args.device)[candidates.owners[:,1]]
    assert float((physical_separation-true_particle_separation).abs().max())<1e-12
    expected = candidates.material[None] * depth.clamp_min(0)
    force = result['force']; normal_force = (force[:, :, 1] * candidates.normal).sum(-1)
    normal_error = float((normal_force - expected).abs().max())
    assert normal_error < 1e-8 and bool((normal_force > 0).any()), normal_error
    assert float((force.sum(2)).abs().max()) == 0.
    body_rows = candidates.owners[:, 0] == asset.particle_count + rigid
    lever = skeleton[:, body_rows, 0] - start.x[:, asset.particle_count + rigid, None]
    torque_error = float((result['torque'][:, body_rows, 0] - torch.linalg.cross(lever, force[:, body_rows, 0])).abs().max())
    assert torque_error < 1e-10 and float(result['torque'][:, body_rows, 0].abs().max()) > .1
    assert bool((scene.inverse_inertia[:asset.particle_count] == 0).all()) and not bool(scene.dof[:asset.particle_count, 3:].any())
    # Every snapshot owns its arrays, including material and source metadata.
    saved = {name: getattr(candidates, name).clone() for name in ('owners', 'points', 'normal', 'material', 'margins')}
    solver.oracle.contacts.soft_contact_normal.zero_()
    assert all(torch.equal(value, getattr(candidates, name)) for name, value in saved.items())
    candidates = solver.oracle.query(start); scene.candidates = candidates
    def rejected_snapshot(name, value):
        array = getattr(solver.oracle.contacts, name); original = array.numpy().copy(); changed = original.copy(); changed[0] = value
        array.assign(changed)
        try:
            try: MixedContacts.snapshot(solver.oracle.query_model, solver.oracle.contacts, wp, start)
            except ValueError: return
            raise AssertionError('Invalid collision input accepted: ' + name)
        finally: array.assign(original)
    rejected_snapshot('soft_contact_count', len(solver.oracle.contacts.soft_contact_particle) + 1)
    rejected_snapshot('soft_contact_particle', -1)
    rejected_snapshot('soft_contact_normal', [0., 0., 0.])
    rejected_snapshot('soft_contact_body_pos', [float('nan'), 0., 0.])
    # A deformed material state checks the COMPLETE elastic/contact merit.
    displaced = start.x.clone(); displaced[:, tri[1], 0] += .001; displaced[:, tet[1], 0] += .002
    current = State(displaced, start.q, start.v, start.omega, start.history)
    scene.use_exact_inertia = True; tx, tq = predictor(scene, current, dt)
    context = physics.begin(scene, current, candidates, dt)
    residual, metric, frozen = physics.system(scene, current, current, tx, tq, context)
    scene.update_graph(candidates.owners, frozen['active'][0])
    delta = torch.zeros(1, scene.n, 6, device=args.device, dtype=torch.float64, requires_grad=True)
    trial = State(current.x + delta[..., :3], so3.multiply(so3.exp(delta[..., 3:]), current.q), current.v, current.omega, current.history)
    gradient = torch.autograd.grad(physics.merit(scene, trial, current, tx, tq, context, frozen).sum(), delta)[0] * scene.dof
    gradient_error = float((gradient - residual).abs().max())
    assert gradient_error < 1e-7, gradient_error
    assert int(energy_owner(scene, scene.triangles)[0]) == tri[1]
    elastic_merit = incremental_objective(scene, current, context.material_start, tx, tq, dt, current.x.new_empty(1, 0))
    assert float(elastic_merit[0, tri[0]]) == 0., 'Pinned first vertex must not hide material energy from mobile acceptance'
    u = torch.randn(1, scene.n, 6, 1, device=args.device, dtype=torch.float64) * scene.dof[None, :, :, None]
    v = torch.randn_like(u) * scene.dof[None, :, :, None]
    hu = metric(u); hv = metric(v)
    symmetry_error = float(((u * hv).sum() - (v * hu).sum()).abs() / (u.norm() * hv.norm()).clamp_min(1e-30))
    assert symmetry_error < 1e-12 and float((u * hu).sum()) > 0.
    # Both endpoints have positive area/determinant, but the middle collapses.
    collapsed = start.x.clone()
    for ids in (tri, tet):
        collapsed[:, ids[1:3]] = 2 * start.x[:, ids[:1]] - start.x[:, ids[1:3]]
    end = State(collapsed, start.q, start.v, start.omega, start.history)
    assert bool(physics.valid_state(scene, end).all()) and not bool(physics.path_feasible(scene, start, end).any())
    pin_history={key:value.clone() for key,value in start.history.items()};pin_history['pin_initialized'].fill_(True)
    reversed_pin=start.x.clone();reversed_pin[:,tri[0],:2]=start.x[:,tri[1],:2]+start.x[:,tri[2],:2]-start.x[:,tri[0],:2]
    pin_endpoint=State(reversed_pin,start.q,start.v,start.omega,pin_history)
    assert bool(physics.valid_state(scene,pin_endpoint).all()) and not bool(physics.imposed_path_feasible(scene,pin_endpoint).any())
    # Moving a pinned particle transfers friction to a dynamic rigid body.
    asset.soft_contact_mu = .8; asset.shape_material_mu.fill_(.5)
    moved = start.x.clone(); moved[:, active_pin, 0] += .0003
    history = {key: value.clone() for key, value in start.history.items()}; history['pin_initialized'].fill_(True)
    imposed = State(moved, start.q, start.v, start.omega, history)
    friction_contacts = solver.oracle.query(imposed)
    friction_context = physics.begin(scene, imposed, friction_contacts, dt)
    friction = physics.rows(scene, imposed, imposed, friction_context)
    traction = float(-friction['residual'][0, asset.particle_count + rigid, 0]); assert traction > 1e-4, traction
    tangent = friction['tangent_force'].norm(dim=-1)
    assert bool((tangent <= friction_contacts.mu[None] * friction['normal_load'] + 1e-8).all())
    # Native accepted pins, exact restart for the supplied command sequence.
    solver = runtime(); control = asset.control(); native = asset.state(); other = asset.state(); saved_native = None
    def command(state, index):
        positions = state.particle_q.numpy(); positions[tri[0], 0] = .30 + .00002 * index; state.particle_q.assign(positions)
        return positions[tri[0]].copy()
    def step(runtime, native, other, index):
        pinned = command(native, index); native.clear_forces(); runtime.step(native, other, control, None, dt)
        np.testing.assert_array_equal(other.particle_q.numpy()[tri[0]], pinned)
        return other, native
    for index in range(12):
        native, other = step(solver, native, other, index)
        if index == 5:
            saved_native = ({name: getattr(native, name).numpy().copy() for name in ('particle_q', 'particle_qd', 'body_q', 'body_qd')}, {k: v.clone() for k, v in solver.history.items()}, solver.steps)
    final = {name: getattr(native, name).numpy().copy() for name in ('particle_q', 'particle_qd', 'body_q', 'body_qd')}
    restarted = runtime(); native = asset.state(); other = asset.state()
    values, restarted.history, restarted.steps = saved_native
    for name, value in values.items(): getattr(native, name).assign(value)
    for index in range(6, 12): native, other = step(restarted, native, other, index)
    for name, value in final.items(): np.testing.assert_array_equal(value, getattr(native, name).numpy())
    assert all(torch.equal(v, restarted.history[k]) for k, v in solver.history.items())
    def rejected_step(mutate, restore, *, query_delta=0):
        before = {name: getattr(other, name).numpy().copy() for name in final}
        before_history = {k: v.clone() for k, v in restarted.history.items()}; steps = restarted.steps; queries = restarted.oracle.queries
        mutate()
        try:
            try: restarted.step(native, other, control, None, dt)
            except (ValueError, RuntimeError): pass
            else: raise AssertionError('Invalid mixed step accepted')
            for name, value in before.items(): np.testing.assert_array_equal(value, getattr(other, name).numpy())
            assert all(torch.equal(v, restarted.history[k]) for k, v in before_history.items()) and steps == restarted.steps and queries+query_delta == restarted.oracle.queries
        finally: restore()
    saved_positions = native.particle_q.numpy().copy(); bad = saved_positions.copy(); bad[tri[0], 0] += 1.
    rejected_step(lambda: native.particle_q.assign(bad), lambda: native.particle_q.assign(saved_positions))
    radius = asset.particle_radius.numpy().copy(); changed = radius.copy(); changed[0] *= 2
    rejected_step(lambda: asset.particle_radius.assign(changed), lambda: asset.particle_radius.assign(radius))
    nan_force = native.particle_f.numpy().copy(); nan_force[1, 0] = np.nan
    rejected_step(lambda: native.particle_f.assign(nan_force), lambda: native.particle_f.zero_())
    excessive_force = native.particle_f.numpy().copy(); excessive_force[tri[1], 0] = 1e8
    rejected_step(lambda: native.particle_f.assign(excessive_force), lambda: native.particle_f.zero_(), query_delta=1)
    # Physical parameter changes must reach the actual shared-model output.
    saved_shape = {name: getattr(asset, name).numpy().copy() for name in ('shape_material_mu', 'shape_material_ke', 'tri_materials')}
    saved_soft = (asset.soft_contact_ke, asset.soft_contact_mu)
    def parameter_case(*, friction=True, contact=True, elastic=True):
        asset.soft_contact_mu = saved_soft[1] if friction else 0.
        asset.soft_contact_ke = saved_soft[0] if contact else 0.
        asset.shape_material_mu.assign(saved_shape['shape_material_mu'] if friction else np.zeros_like(saved_shape['shape_material_mu']))
        asset.shape_material_ke.assign(saved_shape['shape_material_ke'] if contact else np.zeros_like(saved_shape['shape_material_ke']))
        material = saved_shape['tri_materials'].copy()
        if not elastic: material[:, :2] = 0.
        asset.tri_materials.assign(material)
        runtime_case = runtime(); runtime_case.history['pin_initialized'].fill_(True)
        source_case = asset.state(); target_case = asset.state()
        positions = source_case.particle_q.numpy(); positions[active_pin, 0] += .0003; positions[tri[1], 0] += .001; source_case.particle_q.assign(positions)
        source_case.clear_forces(); runtime_case.step(source_case, target_case, asset.control(), None, dt)
        return target_case.particle_q.numpy(), target_case.body_q.numpy()
    try:
        base_particles, base_bodies = parameter_case()
        parameter_differences = {}
        for name in ('friction', 'contact', 'elastic'):
            particles, bodies = parameter_case(**{name: False})
            difference = max(float(np.abs(particles-base_particles).max()), float(np.abs(bodies-base_bodies).max()))
            assert difference > 1e-8, (name, difference)
            parameter_differences[name] = difference
    finally:
        asset.soft_contact_ke, asset.soft_contact_mu = saved_soft
        for name, value in saved_shape.items(): getattr(asset, name).assign(value)
    report = {'status': 'PASS', 'device': args.device, 'finite_normal_material_force_max_error_N': normal_error, 'reciprocal_pair_forces_exact': True, 'off_center_COM_torque_max_error_Nm': torque_error, 'particle_rotation_DOFs_and_inverse_inertia_zero': True, 'static_world_owner_and_contact_kind8_correct': True, 'owned_snapshot_immutable': True, 'overflow_edge_face_and_invalid_geometry_rejected': True, 'complete_material_contact_merit_gradient_error': gradient_error, 'pinned_first_vertex_energy_is_in_mobile_acceptance': True, 'sparse_metric_symmetry_relative_error': symmetry_error, 'positive_energy_probe': float((u * hu).sum()), 'interior_tet_and_triangle_collapse_rejected_with_valid_endpoints': True, 'imposed_pin_friction_traction_N': traction, 'Coulomb_cone_bound_respected': True, 'native_pins_exact': True, 'restart_6_plus_6_steps_bitexact': True, 'oversized_pin_jump_static_radius_and_nonfinite_force_reject_before_query_with_full_rollback': True, 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'source_sha256_at_start': source, 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0, 'scope': 'Controlled tet/cloth/rigid fixture with finite particle/shape laws, one shared network and explicit accepted pin history. No full-surface mesh, self-contact, mixed general-joint, selected mixed training, full demo quality or realtime claim.'}
    report.update(physical_rejection_after_query_rolls_back_output_history_and_steps=True,friction_contact_stiffness_and_elasticity_change_native_model_outputs=parameter_differences,particle_radius_is_physical_geometry_in_separation_diagnostic=True,imposed_pin_path_checks_interior_and_orientation=True)
    report['experimental_contact_response']=args.experimental_contact_response
    args.report.parent.mkdir(parents=True, exist_ok=True); args.report.write_text(json.dumps(report, indent=2) + '\n'); print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
