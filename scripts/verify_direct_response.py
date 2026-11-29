"""Verify v33 operator removal, physical forces, gradients and resident state."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.augmentation_data import load_reference, advance
    from wp_vbd.mixed_experiment import select
    from wp_vbd.multirate_window import inputs_for_span
    from wp_vbd.physics import elastic_nodes
    from wp_vbd.material_damping import damping_system
    from wp_vbd.gpu_state_runtime import GPUState
    from wp_vbd.linearization_mode import first_order_rows
    from wp_vbd.conditional_experts import ConditionalExperts
    torch.set_num_threads(1)
    wp.init()
    wp.set_device('cpu')
    # Active contact, rotation, nonzero COM, damping and Coulomb sliding.
    # Cold trajectory frames alone often have no active contacts.
    from wp_vbd.rigid_contact_rows import ContactContext, evaluate
    from wp_vbd import math3d as so3
    torch.manual_seed(17)
    def random(*shape):return torch.randn(*shape,dtype=torch.float64)
    position=random(1,17,2,3);rotation=so3.normalize(random(1,17,2,4))
    previous=position+.002*random(1,17,2,3)
    old_rotation=so3.normalize(rotation+.01*random(1,17,2,4))
    com=random(17,2,3)*.03;points=random(17,2,3)*.04;offset=random(17,2,3)*.001
    normal=so3.normalize(random(17,3));depth=random(1,17)*.002+.01
    surface_speed=random(1,17,3)*.1
    scalar=torch.ones(1,17,dtype=torch.float64)
    context=ContactContext(3000*scalar,1200*scalar,400*scalar,3*scalar,.7*scalar,
        2*normal[None].expand(1,-1,-1),torch.zeros(1,17,3,dtype=torch.float64),.02*scalar,.005)
    arguments=(position,rotation,previous,old_rotation,com,points,offset,normal,depth,surface_speed,context)
    dense=evaluate(*arguments)
    with first_order_rows():simple=evaluate(*arguments)
    for key in ('force','torque','tangent_force','valid'):
        assert torch.equal(dense[key],simple[key]),key
    assert 'self_metric' not in simple and float(simple['tangent_force'].norm())>0
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = {**saved['model_config'], 'direct_state_response': True, 'analytic_predictor_rounds': 1,
           'unroll': 1, 'rod_unroll': 1, 'direct_repair_sweeps': 2}
    model = MixedSolver(cfg)
    missing, extra = model.load_state_dict(saved['model'], strict=False)
    assert all(k.startswith('direct_response.') for k in missing) and not extra
    rows = json.loads(args.collection.read_text())['scenes']
    results = []
    for family in ('rigid_soft', 'soft_cloth', 'cable_cloth', 'joint'):
        row = next(r for r in rows if r['family'] == family and r['split'] == 'training')
        scene, states = load_reference(row['path'], wp, newton, 'cpu')
        current = select(states, slice(1, 2))
        dt = scene.metadata['dt']
        actions = inputs_for_span(states, 1, 1, durations=[dt])
        # Material force and damping outputs agree while blocks/terms are absent.
        full, blocks = elastic_nodes(scene, current.x)
        force, absent = elastic_nodes(scene, current.x, linearize=False)
        assert absent is None and torch.equal(full, force)
        full_d, _, _ = damping_system(scene, current.x, current.x, dt)
        force_d, absent, terms = damping_system(scene, current.x, current.x, dt, linearize=False)
        assert absent is None and not terms and torch.equal(full_d, force_d)
        # Guard the actual neural invocation against expensive legacy modules.
        original = model.direct_response.forward
        def guarded(*a, **kw):
            with patch('wp_vbd.protected_response.ProtectedCoarse', side_effect=AssertionError('H coarse in direct network')), \
                 patch('wp_vbd.inverse_response.energy_gram', side_effect=AssertionError('energy Gram in direct network')), \
                 patch('wp_vbd.inverse_response.inverse_replacement', side_effect=AssertionError('inverse amplitude solve')):
                return original(*a, **kw)
        with patch.object(model.direct_response, 'forward', side_effect=guarded):
            result, diagnostic = advance(model, scene, current, actions, dt, wp)
        assert bool(diagnostic['accepted'].all())
        loss = result.x.square().mean() + result.v.square().mean()
        loss.backward()
        gradient = model.direct_response.local[-1].weight.grad
        assert gradient is not None and bool(torch.isfinite(gradient).all()) and float(gradient.norm()) > 0
        model.zero_grad(set_to_none=True)
        # Refresh an actual candidate through both row paths, including surface,
        # finite joints, self contact and native rod composition.
        contract = scene.metadata['contract']
        from wp_vbd import surface_joint_system, self_contact_system, elastic_rod_system
        physics = {'elastic_surface_joint_contact_v38': surface_joint_system,
                   'elastic_surface_joint_self_contact_v58': self_contact_system,
                   'elastic_rod_surface_joint_self_contact_v222': elastic_rod_system}[contract]
        scene.candidates = scene.geometry_oracle.query(current)
        context = physics.begin(scene, current, scene.candidates, dt)
        with torch.no_grad():
            dense = physics.rows(scene, current, current, context)
            with first_order_rows():
                simple = physics.rows(scene, current, current, context)
        assert not simple['terms']
        for name in ('residual', 'tangent_force', 'raw_depth', 'active', 'valid'):
            assert torch.equal(dense[name], simple[name]), (family, name)
        # Native-compatible resident state must reproduce the old native read,
        # including COM offsets and quaternion FP32 quantization.
        source = scene.geometry_oracle.source_model
        native = source.state()
        from wp_vbd.mixed_contact_runtime import MixedContactExampleSolver
        dummy = SimpleNamespace(scene=scene, wp=wp, resident_state=None, history=current.history)
        MixedContactExampleSolver._write_native_output(dummy, native, current)
        expected = MixedContactExampleSolver.read(dummy, native)
        resident = GPUState(scene)
        resident.publish(native, current)
        actual = resident.read(native, wp, current.history)
        for name in ('x', 'q', 'v', 'omega'):
            assert torch.equal(getattr(expected, name), getattr(actual, name)), (family, name)
        from wp_vbd.geometric_response import prepare
        maximum_orthogonality_error = 0.
        for plan in prepare(scene):
            q = plan.basis.flatten(0, 1)
            gram = q.T @ (plan.weight.flatten()[:, None]*q)
            error = (gram-torch.eye(len(gram), dtype=gram.dtype)).abs().amax() if len(gram) else gram.new_tensor(0.)
            assert float(error) < 1e-9
            maximum_orthogonality_error = max(maximum_orthogonality_error, float(error))
        results.append(dict(family=family, finite_nonzero_gradient=True, rows_exact=True,
            material_forces_exact=True, no_material_blocks=True, resident_state_exact=True,
            reference_basis_orthogonality_error=maximum_orthogonality_error))
    # Cloned dense experts preserve the initial function; no routed token drops.
    torch.manual_seed(3)
    dense = torch.nn.Sequential(torch.nn.Linear(12, 24), torch.nn.SiLU(), torch.nn.Linear(24, 12))
    experts = ConditionalExperts(dense, 4, 2)
    value = torch.randn(2, 19, 12, requires_grad=True)
    delta = (experts(value)-dense(value)).abs().amax()
    assert float(delta) < 1e-6
    assert int(experts.last_counts.sum()) == 2*19*2
    experts(value).square().mean().backward()
    assert torch.isfinite(value.grad).all()
    report = dict(status='PASS', device='cpu', cases=results, active_rotating_contact_force_equality=True,
                  dense_expert_initialization_max_error=float(delta.detach()),
                  scope='Operator contracts and one-step gradients, not full tasks or v33 training convergence')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
