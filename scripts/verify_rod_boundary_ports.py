"""Independent harmonic, current-Jacobian and gradient checks for rod pins."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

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
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_system import material_rows
    from wp_vbd.rod_material_ports import fields
    from wp_vbd.rod_rows import RodContext, automatic_rho
    from wp_vbd.data import State
    from wp_vbd import math3d as so3

    torch.set_num_threads(1)
    torch.manual_seed(20261102)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    _, solvers, _ = make_example('cable.example_cable_initial_rest_pose', reference=False, preserve_defaults=True)
    configuration = solvers[0][1]
    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD is forbidden in boundary field verification')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    legacy = {}
    legacy_commit = 'd9be18e637998fd3e8df71602b42e65615ce1be8'
    old_source = subprocess.check_output(['git', 'show', legacy_commit+':src/wp_vbd/rod_material_ports.py'], cwd=ROOT)
    exec(compile(old_source, 'legacy_rod_material_ports.py', 'exec'), legacy)
    fixtures = []
    for label, pins in [('free_chain', []), ('single_tail', [11]), ('two_tips', [0, 11]), ('interior_and_tips', [0, 5, 11])]:
        points = [wp.vec3(i*.035, .015*np.sin(i*.3), .4+.02*np.cos(i*.2)) for i in range(13)]
        fixtures.append((label, newton.Rod(points, radius=.003), pins))
    points = [wp.vec3(0., 0., .5)]
    edges = []
    for branch in range(3):
        previous = 0
        angle = branch*2*np.pi/3
        for i in range(1, 7):
            points.append(wp.vec3(i*.035*np.cos(angle), i*.035*np.sin(angle), .5+.002*i*i))
            edges.append((previous, len(points)-1))
            previous = len(points)-1
    fixtures.append(('three_branch_tips', newton.Rod(points, edges=edges, radius=.003), [5, 11, 17]))
    results = []
    for label, rod, pin_indices in fixtures:
        builder = newton.ModelBuilder(gravity=(0., 0., -9.81))
        bodies, _ = builder.add_rod(rod=rod, stretch_stiffness=1000., bend_stiffness=10., bend_damping=.05,
                                    body_frame_origin='start')
        for index in pin_indices:
            body = int(bodies[index])
            builder.body_mass[body] = builder.body_inv_mass[body] = 0.
            builder.body_inertia[body] = builder.body_inv_inertia[body] = wp.mat33(0.)
        builder.color()
        model = builder.finalize()
        scene = export_model(model, configuration, label, newton, .001, 'cpu')
        start = scene.initial_state(model, wp)
        delta = torch.randn(1, scene.n, 6, dtype=torch.float64)*2e-4*scene.dof
        current = State(start.x+delta[..., :3], so3.multiply(so3.exp(delta[..., 3:]), start.q), start.v, start.omega, start.history)
        spec = scene.rod
        zero = start.x.new_zeros(1, len(spec.joints), 3)
        rho = automatic_rho(spec.joint_stiffness, spec.rod_inverse_mass[spec.joints], spec.rod_inverse_inertia[spec.joints], .001)
        context = RodContext(spec.joint_stiffness, rho, torch.cat((zero, zero), -1), torch.cat((zero, zero), -1),
                             torch.cat((zero, zero), -1), spec.rod_damping, zero, zero, .001, geometry_fp64=True)
        jacobian = material_rows(scene, current, SimpleNamespace(rod=context))['jacobian'].detach()
        weight_error = boundary_error = field_error = strain_error = 0.
        legacy_equal = None
        dense_weights = []
        for plan in scene.rod_boundary_plans:
            nodes, pins = plan.nodes.tolist(), plan.pins.tolist()
            lookup = {node: i for i, node in enumerate(nodes)}
            laplacian = np.zeros((len(nodes), len(nodes)))
            for parent, child in spec.joints.tolist():
                if parent not in lookup:
                    continue
                i, j = lookup[parent], lookup[child]
                conductance = 1/max(float((scene.rest_x[parent]-scene.rest_x[child]).norm()), 1e-12)
                laplacian[i, i] += conductance
                laplacian[j, j] += conductance
                laplacian[i, j] -= conductance
                laplacian[j, i] -= conductance
            fixed = [lookup[node] for node in pins]
            free = sorted(set(range(len(nodes)))-set(fixed))
            expected = np.zeros_like(plan.weights.numpy())
            expected[fixed] = np.eye(len(pins))
            expected[free] = np.linalg.solve(laplacian[np.ix_(free, free)], -laplacian[np.ix_(free, fixed)])
            weight_error = max(weight_error, float(np.max(np.abs(plan.weights.numpy()-expected))))
            assert weight_error < 1e-11
            assert plan.weights.min() >= -1e-12 and plan.weights.max() <= 1+1e-12
            dense_weights.append(torch.as_tensor(expected))
        for profile in [None, torch.randn(1, len(spec.joints), 6, dtype=torch.float64)*.01]:
            actual, valid = fields(scene, jacobian, profile)
            assert bool(valid.all()) and bool(torch.isfinite(actual).all())
            # Independent serial integration and independently solved dense
            # Dirichlet weights verify the complete parallel construction.
            raw = torch.zeros_like(actual)
            transport = torch.eye(6, dtype=torch.float64)[None, None].repeat(1, scene.n, 1, 1)
            for row in scene.rod_integration_order:
                parent, child = int(scene.rod_integration_parent[row]), int(scene.rod_integration_child[row])
                side = int(scene.rod_integration_child_role[row])
                jp, jc = jacobian[:, row, :, 1-side], jacobian[:, row, :, side]
                length = (scene.rest_x[child]-scene.rest_x[parent]).norm()
                desired = (torch.diag(torch.cat((length.expand(3), (length/scene.length).expand(3))))[None]
                           if profile is None else torch.diag_embed(profile[:, row]))
                raw[:, child] = torch.linalg.solve(jc, desired-jp@raw[:, parent])
                transport[:, child] = torch.linalg.solve(jc, -jp@transport[:, parent])
            expected = raw.clone()
            for plan, weights in zip(scene.rod_boundary_plans, dense_weights):
                coefficients = torch.linalg.solve(transport[:, plan.pins], raw[:, plan.pins])
                expected[:, plan.nodes] -= transport[:, plan.nodes]@torch.einsum('np,bpij->bnij', weights, coefficients)
                boundary_error = max(boundary_error, float(expected[:, plan.pins].abs().max()))
                # Subtracting a weighted neutral field introduces precisely
                # the difference of its scalar endpoint weights in each row.
                local = {node: i for i, node in enumerate(plan.nodes.tolist())}
                for row, (parent, child) in enumerate(spec.joints.tolist()):
                    if parent not in local:
                        continue
                    weighted_p = torch.einsum('p,bpij->bij', weights[local[parent]], coefficients)
                    weighted_c = torch.einsum('p,bpij->bij', weights[local[child]], coefficients)
                    jp, jc = jacobian[:, row, :, 0], jacobian[:, row, :, 1]
                    raw_strain = jp@raw[:, parent]+jc@raw[:, child]
                    expected_strain = raw_strain-jc@transport[:, child]@(weighted_c-weighted_p)
                    evaluated = jp@expected[:, parent]+jc@expected[:, child]
                    strain_error = max(strain_error, float((evaluated-expected_strain).abs().max()))
            expected *= scene.dof[None, :, :, None]
            field_error = max(field_error, float((actual-expected).abs().max()))
            assert field_error < 1e-10*max(1., float(expected.abs().max()))
            assert boundary_error < 1e-10 and strain_error < 1e-10
            assert not bool(actual[:, ~scene.movable].any()) and float(actual[:, scene.movable].norm()) > 0
            if not scene.rod_boundary_plans:
                assert torch.equal(actual, legacy['fields'](scene, jacobian, profile)[0])
                legacy_equal = True
        variable = jacobian.clone().requires_grad_(True)
        direction = torch.randn_like(variable)
        profile = torch.randn(1, len(spec.joints), 6, dtype=torch.float64)*.01
        def objective(j):
            value, valid = fields(scene, j, profile)
            assert bool(valid.all())
            return value.square().sum()
        gradient, = torch.autograd.grad(objective(variable), variable)
        assert bool(torch.isfinite(gradient).all()) and float(gradient.norm()) > 0
        epsilon = 1e-6
        finite_difference = (objective(jacobian+epsilon*direction)-objective(jacobian-epsilon*direction))/(2*epsilon)
        derivative = (gradient*direction).sum()
        gradient_error = float((finite_difference-derivative).abs()/max(1., float(derivative.abs())))
        assert gradient_error < 1e-6, (label, gradient_error)
        row = {'fixture': label, 'bodies': model.body_count, 'prescribed_bodies': len(pin_indices),
               'boundary_plans': len(scene.rod_boundary_plans), 'maximum_COM_offset_m': float(scene.body_com.norm(dim=-1).max()),
               'tree_weights_vs_independent_dense_max_error': weight_error,
               'parallel_fields_vs_serial_dense_max_error': field_error, 'unmasked_boundary_max_error': boundary_error,
               'current_material_row_identity_max_error': strain_error, 'directional_gradient_relative_error': gradient_error,
               'gradient_norm': float(gradient.norm()), 'legacy_single_boundary_or_free_bitexact': legacy_equal}
        results.append(row)
        print(json.dumps(row), flush=True)
    result = {'status': 'PASS', 'device': 'cpu', 'results': results, 'legacy_source_commit': legacy_commit,
              'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'module_sha256': {name: hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in
                                ['rod_boundary_ports.py', 'rod_material_ports.py', 'rod_contact_scene.py']},
              'scope': 'Reference harmonic trial spaces, current physical rod Jacobians, prescribed DOFs and exact backward only. Contact history, complete native lifecycle, selected training and full task quality remain separate requirements.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
