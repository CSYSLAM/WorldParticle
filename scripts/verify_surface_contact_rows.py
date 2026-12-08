"""Check real analytic face/edge rows and vertex compatibility on CPU."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from wp_vbd.newton_source import activate_newton_source
activate_newton_source()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True); args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd import math3d as so3, surface_contact_rows as physics
    from wp_vbd.soft_surface_ports import SoftSurfacePorts, native_state
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_system import ContactMetric
    torch.set_num_threads(1); torch.manual_seed(20261101)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    def inverse_mass(model, state):
        n, b = model.particle_count, model.body_count
        inverse = state.x.new_zeros(1, n+b+1, 6, 6)
        # Use the new model's FP64 physical mass convention, rather than
        # the source's separately rounded FP32 inverse-mass cache.
        particle_mass = wp.to_torch(model.particle_mass).double()
        active = (wp.to_torch(model.particle_flags).long() & int(newton.ParticleFlags.ACTIVE)) != 0
        particle_inverse = torch.where(active & (particle_mass > 0), particle_mass.clamp_min(1e-30).reciprocal(), 0.)
        body_inverse = state.x.new_zeros(b)
        if b:
            body_mass = wp.to_torch(model.body_mass).double()
            dynamic = wp.to_torch(model.body_flags).long() == int(newton.BodyFlags.DYNAMIC)
            body_inverse = torch.where(dynamic & (body_mass > 0), body_mass.clamp_min(1e-30).reciprocal(), 0.)
        mass = torch.cat((particle_inverse, body_inverse, state.x.new_zeros(1)))
        inverse[..., :3, :3] = mass[None, :, None, None]*torch.eye(3, dtype=torch.float64)
        if b:
            rotation = so3.matrix(state.q[:, n:n+b])
            inverse[:, n:n+b, 3:, 3:] = rotation@wp.to_torch(model.body_inv_inertia).double()@rotation.transpose(-1, -2)
            inverse[:, n:n+b, 3:, 3:] *= (body_inverse > 0)[None, :, None, None]
        return inverse
    def check(model, native, contacts, dt, epsilon):
        snapshot = SoftSurfacePorts.snapshot(model, contacts, wp)
        start, com, body_mask = native_state(model, native, wp)
        material = physics.export_material(model, snapshot, wp, newton)
        inverse = inverse_mass(model, start)
        context = physics.begin(snapshot, start, com, inverse, dt, material, epsilon)
        with torch.no_grad():
            closed_form = physics.begin(snapshot, start, com, inverse, dt, material, epsilon,
                                        closed_form_tangent=True)
        assert torch.equal(context.rho_n, closed_form.rho_n)
        torch.testing.assert_close(context.rho_t, closed_form.rho_t, rtol=5e-13, atol=0.)
        displacement = torch.randn(1, len(com), 6, dtype=torch.float64)*1e-5
        displacement[:, :model.particle_count, :3] += displacement.new_tensor([.0001, -.0001, -.0002])
        displacement[:, :model.particle_count, 3:] = 0; displacement[:, -1] = 0
        current = State(start.x+displacement[..., :3], so3.multiply(so3.exp(displacement[..., 3:]), start.q), start.v, start.omega)
        frozen = physics.rows(snapshot, current, com, context)
        assert bool(frozen['valid'].all()) and bool(frozen['active'].any())
        perturbation = torch.zeros_like(displacement, requires_grad=True)
        variable = State(current.x+perturbation[..., :3], so3.multiply(so3.exp(perturbation[..., 3:]), current.q), current.v, current.omega)
        energy = physics.merit(snapshot, variable, com, context, frozen).sum()
        gradient, = torch.autograd.grad(energy, perturbation)
        residual_error = float((gradient-frozen['residual']).abs().max())
        assert residual_error < 1e-9*max(1., float(frozen['residual'].abs().max()))
        with torch.no_grad():
            for dual in (context.dual_t, frozen['tangent_force']):
                trial_context = SimpleNamespace(**{**vars(context), 'dual_t': dual})
                prepared = physics.prepare_merit(trial_context, frozen)
                for candidate in (start, current):
                    reference = physics.merit(snapshot, candidate, com, trial_context, frozen)
                    actual = physics.merit(snapshot, candidate, com, trial_context, frozen, prepared=prepared)
                    assert torch.equal(actual, reference)
        dof = torch.ones(len(com), 6, dtype=torch.bool); dof[:model.particle_count, 3:] = False; dof[-1] = False
        metric = ContactMetric(current.x.new_zeros(1, len(com), 6, 6), [frozen['metric_term']], dof)
        vector = torch.randn(1, len(com), 6, 2, dtype=torch.float64)
        metric_energy = (vector*metric(vector)).sum()
        assert float(metric_energy) >= -1e-12
        zero = physics.SurfaceMaterial(material.stiffness*0, material.damping*0, material.friction*0)
        zero_context = physics.begin(snapshot, start, com, inverse_mass(model, start), dt, zero, epsilon)
        empty = physics.rows(snapshot, current, com, zero_context)
        assert not bool(empty['residual'].any()) and not bool(empty['metric_term'].weight.any())
        assert not bool(physics.merit(snapshot, current, com, zero_context, empty).any())
        changes = {}
        variants = {'stiffness': physics.SurfaceMaterial(material.stiffness*2, material.damping, material.friction),
                    'damping': physics.SurfaceMaterial(material.stiffness, material.damping*0, material.friction),
                    'friction': physics.SurfaceMaterial(material.stiffness, material.damping, material.friction*0)}
        for name, altered in variants.items():
            changed_context = physics.begin(snapshot, start, com, inverse_mass(model, start), dt, altered, epsilon)
            changed = physics.rows(snapshot, current, com, changed_context)
            changes[name] = float((changed['residual']-frozen['residual']).abs().max())
            assert changes[name] > 0, name
        return {'active_rows': int(frozen['active'].sum()), 'gradient_merit_max_error': residual_error,
                'sparse_metric_energy': float(metric_energy), 'zero_material_force_metric_energy_exactly_zero': True,
                'parameter_max_residual_changes': changes}, (snapshot, start, current, com, material, context, frozen, dof)
    results = []
    for identifier in ('vbd.example_vbd_gripper_soft_triangle', 'vbd.example_vbd_gripper_soft_grid'):
        example, configurations, _ = make_example(identifier, reference=False, preserve_defaults=True)
        configuration = configurations[0][1]
        pose = example.state_0.body_q.numpy(); fingers = np.abs(pose[:, 1]) > .5*example.params['open_half_gap']
        pose[fingers, 1] = np.sign(pose[fingers, 1])*example.params['closed_half_gap']; example.state_0.body_q.assign(pose)
        example.collision_pipeline.collide(example.state_0, example.contacts)
        row, packed = check(example.model, example.state_0, example.contacts, example.sim_dt, configuration['friction_epsilon'])
        snapshot, start, current, com, material, plain_context, _, _ = packed
        owners = tuple(int(i + example.model.particle_count) for i in np.flatnonzero(fingers))
        row_owners = snapshot.ports.ids[:, 0]
        clearance = .00015
        squeezed = current.clone()
        for owner in owners:
            selected = row_owners == owner
            assert bool(selected.any())
            depth = snapshot.geometry(squeezed, com, jacobian=False)[-1][0]
            selected_rows = torch.where(selected)[0]
            penetration = depth[selected] - snapshot.shape_margin[selected]
            index = penetration.argmax()
            # Exercise both receivers even if the authored close ends inside
            # the collision margin at one finger.
            squeeze = (2. * clearance - penetration[index]).clamp_min(0.)
            squeezed.x[:, owner] += squeeze * snapshot.normal[selected_rows[index]]
        safety_context = physics.begin(snapshot, start, com, inverse_mass(example.model, start), example.sim_dt,
                                       material, configuration['friction_epsilon'],
                                       overlap_onset_m=clearance, overlap_owner=owners)
        plain = physics.rows(snapshot, squeezed, com, plain_context)
        safe = physics.rows(snapshot, squeezed, com, safety_context)
        added_force = safe['force'] - plain['force']
        assert all(bool(added_force[:, row_owners == owner].any()) for owner in owners)
        torch.testing.assert_close(safe['normal_load'], plain['normal_load'], rtol=0., atol=0.)
        torch.testing.assert_close(safe['tangent_force'], plain['tangent_force'], rtol=0., atol=0.)
        delta = squeezed.x.new_zeros(1, len(com), 6, requires_grad=True)
        moved = State(squeezed.x + delta[..., :3], so3.multiply(so3.exp(delta[..., 3:]), squeezed.q),
                      squeezed.v, squeezed.omega)
        safety_energy = (physics.merit(snapshot, moved, com, safety_context, safe)
                         - physics.merit(snapshot, moved, com, plain_context, plain)).sum()
        gradient, = torch.autograd.grad(safety_energy, delta)
        added_residual = safe['residual'] - plain['residual']
        torch.testing.assert_close(gradient, added_residual, rtol=1e-10, atol=1e-12)
        results.append({'demo': identifier, **row,
                        'active_overlap_receivers': list(owners),
                        'overlap_force_and_torque_maximum_derivative_error': float((gradient - added_residual).abs().max())})
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in row verification')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    builder = newton.ModelBuilder(gravity=(0., 0., 0.))
    builder.add_particle(wp.vec3(0., 0., .005), wp.vec3(0.), .01, radius=.01)
    builder.add_ground_plane(); builder.color(); model = builder.finalize()
    model.soft_contact_ke = 1000.; model.soft_contact_kd = .1; model.soft_contact_mu = .8
    native = model.state(); pipeline = newton.CollisionPipeline(model, soft_contact_gap=.02, enable_rigid_soft_full_surface_contact=True)
    contacts = pipeline.contacts(); pipeline.collide(native, contacts)
    row, packed = check(model, native, contacts, .01, configuration['friction_epsilon'])
    snapshot, start, current, com, material, context, frozen, dof = packed
    blocked = replace(snapshot, mesh_force_filter=lambda state, _: torch.zeros(
        (len(state.x), len(snapshot.shape)), device=state.x.device, dtype=torch.bool))
    depth = frozen['raw_depth']
    assert not bool(physics.normal_load(blocked, current, com, context, depth).any())
    assert bool((physics.normal_load(blocked, current, com, context, depth, eligible=True) > 0.).any())
    carried_context = SimpleNamespace(**{**vars(context), 'dual_t': frozen['tangent_force']})
    assert bool(carried_context.dual_t.any())
    masked_rows = physics.rows(blocked, current, com, carried_context)
    assert not bool(masked_rows['force'].any())
    assert not bool(physics.merit(blocked, current, com, carried_context, masked_rows).any())
    row['filtered_witness_potential_load_has_zero_force_and_merit'] = True
    from wp_vbd.mixed_contact_scene import export_model
    from wp_vbd.mixed_collision import MixedContacts
    from wp_vbd import rigid_contact_system as vertex
    scene = export_model(model, configuration, 'research.vertex_port_degeneracy', newton, .01, 'cpu')
    old_contacts = MixedContacts.snapshot(model, contacts, wp, start)
    old_context = vertex.begin(scene, start, old_contacts, .01)
    old_rows = vertex.rows(scene, current, start, old_context)
    difference = float((old_rows['residual']-frozen['residual']*scene.dof).abs().max())
    assert difference < 1e-12
    h0 = ContactMetric(current.x.new_zeros(1, len(com), 6, 6), old_rows['terms'], dof)
    h1 = ContactMetric(h0.local, [frozen['metric_term']], dof)
    vector = torch.randn(1, len(com), 6, 2, dtype=torch.float64)
    metric_difference = float((h0(vector)-h1(vector)).abs().max())
    assert metric_difference < 1e-9
    old_merit = vertex.merit(scene, current, start, current.x, current.q, old_context, old_rows, include_inertia=False).sum()
    new_merit = physics.merit(snapshot, current, com, context, frozen).sum()
    assert torch.allclose(old_merit, new_merit, atol=1e-14, rtol=1e-14)
    with torch.no_grad():
        prepared = vertex.prepare_merit(scene, start, current.x, current.q, old_context, old_rows)
        for candidate in (start, current):
            reference = vertex.merit(scene, candidate, start, current.x, current.q, old_context,
                                     old_rows, include_inertia=False)
            assert torch.equal(prepared(candidate), reference)
    # The first compressed trial must already include the damping that its
    # next physical contact evaluation will apply.
    separated = start.clone()
    separated.x[:, 0, 2] += .02
    phase_material = physics.SurfaceMaterial(material.stiffness, material.damping, material.friction * 0)
    phase = physics.begin(snapshot, separated, com, inverse_mass(model, start), .01, phase_material,
                          configuration['friction_epsilon'], contact_phase_damping=True)
    free_rows = physics.rows(snapshot, separated, com, phase)
    assert (free_rows['raw_depth'] < 0).all() and not free_rows['active'].any()
    trial_state = separated.clone()
    trial_state.x[:, 0, 2] += free_rows['raw_depth'][0, 0] - 1e-5
    trial_state.x.requires_grad_(True)
    contact_rows = physics.rows(snapshot, trial_state, com, phase)
    merit = physics.merit(snapshot, trial_state, com, phase, free_rows)
    refreshed_merit = physics.merit(snapshot, trial_state, com, phase, contact_rows)
    torch.testing.assert_close(merit, refreshed_merit, rtol=0., atol=0.)
    expected = .5 * (material.stiffness + material.damping / phase.dt) * contact_rows['raw_depth'].square()
    torch.testing.assert_close(merit, expected, rtol=1e-10, atol=1e-14)
    gradient, = torch.autograd.grad(merit.sum(), trial_state.x)
    torch.testing.assert_close(gradient, contact_rows['residual'][..., :3], rtol=1e-10, atol=1e-12)
    transition = 5e-5
    smooth = physics.begin(snapshot, separated, com, inverse_mass(model, start), .01, phase_material,
                           configuration['friction_epsilon'], contact_phase_damping=True,
                           normal_transition_m=transition)
    smooth_free = physics.rows(snapshot, separated, com, smooth)
    for depth in (-transition, .25 * transition, transition, 2 * transition):
        state = separated.clone()
        state.x[:, 0, 2] += free_rows['raw_depth'][0, 0] - depth
        state.x.requires_grad_(True)
        contact = physics.rows(snapshot, state, com, smooth)
        matching_load = physics.normal_load(snapshot, state, com, smooth, contact['raw_depth'])
        torch.testing.assert_close(matching_load, contact['normal_load'], rtol=0., atol=0.)
        energy = physics.merit(snapshot, state, com, smooth, smooth_free)
        derivative, = torch.autograd.grad(energy.sum(), state.x, create_graph=True)
        torch.testing.assert_close(derivative, contact['residual'][..., :3], rtol=1e-10, atol=1e-12)
        curvature, = torch.autograd.grad(derivative[0, 0, 2], state.x)
        torch.testing.assert_close(curvature[0, 0, 2], contact['normal_solve_metric'][0, 0, 2, 2],
                                   rtol=1e-10, atol=1e-9)
        if depth < 0:
            assert torch.count_nonzero(energy) == 0 and torch.count_nonzero(curvature) == 0
        else:
            assert torch.all(matching_load < material.stiffness * contact['raw_depth'])
    filtered = replace(snapshot, mesh_force_filter=lambda *_: torch.zeros_like(contact['active']))
    filtered_load = physics.normal_load(filtered, state, com, smooth, contact['raw_depth'])
    assert torch.count_nonzero(filtered_load) == 0
    torch.testing.assert_close(filtered_load, physics.rows(filtered, state, com, smooth)['normal_load'])
    scale = .00015
    owned = int(snapshot.ports.ids[0, 0])
    constrained = physics.begin(snapshot, separated, com, inverse_mass(model, start), .01, phase_material,
                                configuration['friction_epsilon'], contact_phase_damping=True,
                                overlap_onset_m=scale, overlap_owner=owned)
    stronger = physics.begin(snapshot, separated, com, inverse_mass(model, start), .01, phase_material,
                             configuration['friction_epsilon'], contact_phase_damping=True,
                             overlap_onset_m=scale, overlap_owner=owned,
                             overlap_gain=2. * physics.OVERLAP_STABILIZATION_GAIN)
    unrelated = physics.begin(snapshot, separated, com, inverse_mass(model, start), .01, phase_material,
                              configuration['friction_epsilon'], contact_phase_damping=True,
                              overlap_onset_m=scale, overlap_owner=0)
    multiple_owners = physics.begin(snapshot, separated, com, inverse_mass(model, start), .01, phase_material,
                                   configuration['friction_epsilon'], contact_phase_damping=True,
                                   overlap_onset_m=scale, overlap_owner=(0, owned))
    for extra in (-.5 * scale, .1 * scale, 2 * scale):
        state = separated.clone()
        state.x[:, 0, 2] += free_rows['raw_depth'][0, 0] - snapshot.shape_margin[0] - scale - extra
        state.x.requires_grad_(True)
        limited_rows = physics.rows(snapshot, state, com, constrained)
        original = physics.rows(snapshot, state, com, phase)
        torch.testing.assert_close(limited_rows['normal_load'], original['normal_load'], rtol=0., atol=0.)
        torch.testing.assert_close(limited_rows['tangent_force'], original['tangent_force'], rtol=0., atol=0.)
        terminal_rows = physics.rows(snapshot, state, com, constrained, terminal=True)
        torch.testing.assert_close(terminal_rows['force'], limited_rows['force'], rtol=0., atol=0.)
        original_energy = physics.merit(snapshot, state, com, phase, original)
        energy = physics.merit(snapshot, state, com, constrained, limited_rows)
        owned_rows = physics.rows(snapshot, state, com, multiple_owners)
        torch.testing.assert_close(physics.merit(snapshot, state, com, multiple_owners, owned_rows), energy,
                                   rtol=0., atol=0.)
        torch.testing.assert_close(owned_rows['normal_solve_metric'], limited_rows['normal_solve_metric'], rtol=0., atol=0.)
        stronger_rows = physics.rows(snapshot, state, com, stronger)
        stronger_energy = physics.merit(snapshot, state, com, stronger, stronger_rows)
        torch.testing.assert_close(stronger_rows['normal_load'], original['normal_load'], rtol=0., atol=0.)
        torch.testing.assert_close(stronger_energy - original_energy, 2. * (energy - original_energy))
        torch.testing.assert_close(physics.merit(snapshot, state, com, unrelated, original), original_energy,
                                   rtol=0., atol=0.)
        penalty = (energy - original_energy).sum()
        assert float(penalty.detach()) >= 0. and (float(penalty.detach()) > 0.) == (extra > 0.)
        derivative, = torch.autograd.grad(energy.sum(), state.x, create_graph=True)
        torch.testing.assert_close(derivative, limited_rows['residual'][..., :3], rtol=1e-10, atol=1e-12)
        curvature, = torch.autograd.grad(derivative[0, 0, 2], state.x)
        torch.testing.assert_close(curvature[0, 0, 2], limited_rows['normal_solve_metric'][0, 0, 2, 2],
                                   rtol=1e-10, atol=1e-9)
    # Use actual slip to check that the safety force does not enter friction.
    from wp_vbd.linearization_mode import first_order_rows
    sliding = state.clone()
    sliding.x[:, 0, 0] += scale
    sliding_context = SimpleNamespace(**{**vars(constrained), 'material': material})
    plain_context = SimpleNamespace(**{**vars(sliding_context), 'overlap_stabilization': None})
    with torch.no_grad():
        corrected = physics.rows(snapshot, sliding, com, sliding_context)
        plain = physics.rows(snapshot, sliding, com, plain_context)
        assert bool(plain['tangent_force'].any())
        torch.testing.assert_close(corrected['tangent_force'], plain['tangent_force'], rtol=0., atol=0.)
        torch.testing.assert_close(corrected['normal_load'], plain['normal_load'], rtol=0., atol=0.)
        added = corrected['force'] - plain['force']
        assert bool(added.any())
        torch.testing.assert_close(added.sum(dim=-2), torch.zeros_like(added[..., 0, :]), rtol=0., atol=1e-12)
        with first_order_rows():
            force_rows = physics.rows(snapshot, sliding, com, sliding_context)
        torch.testing.assert_close(force_rows['residual'], corrected['residual'], rtol=1e-10, atol=1e-12)
        masked = physics.rows(blocked, sliding, com, sliding_context)
        assert not bool(masked['force'].any())
    wp.to_torch(contacts.soft_contact_count).zero_()
    no_contacts = SoftSurfacePorts.snapshot(model, contacts, wp)
    no_material = physics.export_material(model, no_contacts, wp, newton)
    no_context = physics.begin(no_contacts, start, com, inverse_mass(model, start), .01, no_material, configuration['friction_epsilon'])
    empty_rows = physics.rows(no_contacts, current, com, no_context)
    assert not bool(empty_rows['residual'].any()) and not empty_rows['metric_term'].ids.numel()
    assert not physics.merit(no_contacts, current, com, no_context, empty_rows).numel()
    try: physics.begin(snapshot, start, com, -torch.eye(6, dtype=torch.float64)[None, None].expand(1, len(com), -1, -1), .01, material, configuration['friction_epsilon'])
    except ValueError: pass
    else: raise AssertionError('Negative inverse mass accepted')
    result = {'status': 'PASS', 'device': 'cpu', 'face_edge_results': results, 'vertex_result': row,
              'vertex_residual_difference': difference, 'vertex_metric_apply_difference': metric_difference,
              'vertex_merit_matches_existing_contract': True, 'prepared_merit_exact': True,
              'contact_entry_damping_merit_matches_force': True, 'new_optimizer_updates': 0,
              'smooth_normal_entry_merit_matches_force_and_metric': True,
              'incoming_surface_friction_load_matches_smoothed_and_filtered_contact_rows': True,
              'support_overlap_penalty_force_and_curvature_match_merit': True,
              'support_overlap_penalty_preserves_coulomb_load_and_tangent_force': True,
              'overlap_owner_group_preserves_the_single_receiver_force_energy_and_metric': True,
              'empty_contacts_have_zero_force_and_empty_metric': True, 'negative_inverse_mass_rejected': True,
              'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), ROOT/'src/wp_vbd/contact_ports.py', ROOT/'src/wp_vbd/soft_surface_ports.py', ROOT/'src/wp_vbd/surface_contact_rows.py')},
              'scope': 'Analytic shape local constitutive assembly and derivative/metric checks. This adds no full mixed solver route, mesh force-eligibility filter, motion guard, gripper training or autonomous task acceptance.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
