"""Verify selected self features against the original dense masked formula."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    from wp_vbd.self_contact_system import self_relation_features
    torch.set_num_threads(1)
    torch.manual_seed(174)
    torch.use_deterministic_algorithms(True)
    results = []
    for count in (0, 13):
        for factorized in (False, True):
            b, n = 2, 12
            owners = torch.arange(count*4).reshape(count, 4)%11
            if count:owners[-1] = torch.tensor([7, 8, 9, 10])
            weights = torch.rand(count, 2, 4, dtype=torch.float64)
            weights = weights/weights.sum(-1, keepdim=True)
            ports = PointPorts(owners, weights, torch.zeros(count, 2, dtype=torch.bool),
                               torch.zeros(count, 2, 3, dtype=torch.float64), torch.zeros(n, dtype=torch.bool))
            normal = torch.randn(count, 3, dtype=torch.float64)
            normal = normal/normal.norm(dim=-1, keepdim=True)
            mass = torch.linspace(.2, 1.1, n, dtype=torch.float64)
            mass[7:] = 0.
            mass.requires_grad_()
            scene = SimpleNamespace(mass=mass, length=2., metadata={'particle_count': n-1, 'friction_epsilon': .01})
            x = torch.randn(b, n, 3, dtype=torch.float64)
            q = torch.zeros(b, n, 4, dtype=torch.float64);q[..., 3] = 1.
            v = torch.randn_like(x).requires_grad_();omega = torch.randn_like(x).requires_grad_()
            state = State(x, q, v, omega)
            jacobian = None if factorized else ports.geometry(state, torch.zeros(n, 3, dtype=torch.float64))[1]
            c = SimpleNamespace(ports=ports, kind=torch.arange(count)%2+9,
                                margin=torch.full((count,), .2, dtype=torch.float64), normal=normal)
            ke = (torch.rand(count, dtype=torch.float64)+1).requires_grad_()
            kd = torch.rand(count, dtype=torch.float64).requires_grad_()
            mu = torch.rand(count, dtype=torch.float64).requires_grad_()
            context = SimpleNamespace(dt=1/600, contacts=SimpleNamespace(self_contacts=c),
                                      self_contact=SimpleNamespace(stiffness=ke, damping=kd, friction=mu))
            depth = torch.randn(b, count, dtype=torch.float64).requires_grad_()
            tangent = torch.randn(b, count, 3, dtype=torch.float64).requires_grad_()
            load = torch.rand(b, count, dtype=torch.float64).requires_grad_()
            feedback = torch.rand(b, n, dtype=torch.float64).requires_grad_()
            leaves = [mass, v, omega, ke, kd, mu, depth, tangent, load, feedback]
            for pattern in ('all', 'sparse', 'mixed_batch', 'none', 'reactivated'):
                active = torch.ones(b, count, dtype=torch.bool)
                if pattern == 'sparse':active[:, torch.arange(count)%3 != 0] = False
                if pattern == 'mixed_batch':active[0, ::2] = False;active[1, 1::2] = False
                if pattern == 'none':active.zero_()
                if pattern == 'reactivated':active.zero_();active[:, -1:] = True
                result = {'self_rows': {'active': active, 'jacobian': jacobian, 'raw_depth': depth,
                                        'tangent_displacement': tangent, 'normal_load': load}}
                selected = torch.where(active.any(0))[0]
                dense = self_relation_features(scene, state, context, result, feedback)
                small = self_relation_features(scene, state, context, result, feedback, selected=selected)
                packed = small.new_zeros(b, count, 32).index_copy(1, selected, small)
                assert torch.equal(dense[:, selected], small)
                a = torch.where(active[..., None], dense, 0.)
                z = torch.where(active[..., None], packed, 0.)
                assert torch.equal(a, z)
                ga = torch.autograd.grad(a.square().sum(), leaves, retain_graph=True, allow_unused=True)
                gz = torch.autograd.grad(z.square().sum(), leaves, retain_graph=True, allow_unused=True)
                maximum = 0.;bitexact = True
                for first, second in zip(ga, gz):
                    assert (first is None) == (second is None)
                    if first is not None:
                        assert torch.isfinite(first).all() and torch.isfinite(second).all()
                        torch.testing.assert_close(first, second, rtol=1e-12, atol=1e-12)
                        if first.numel():maximum = max(maximum, float((first-second).abs().max()))
                        bitexact &= torch.equal(first, second)
                results.append({'physical_rows': count, 'batch': b, 'factorized_particle_ports': factorized,
                                'pattern': pattern, 'feature_rows_evaluated': len(selected),
                                'active_feature_values_bitexact': True,
                                'all_input_gradients_bitexact': bitexact,
                                'maximum_input_gradient_difference': maximum})
    paths = [ROOT/'src/wp_vbd'/name for name in ('self_contact_system.py', 'contact_ports.py', 'mixed_solver.py')]
    report = {'status': 'SELF_NEURAL_FEATURE_SELECTION_CPU_EQUIVALENCE_PASS', 'cases': results,
              'physical_candidates_forces_metrics_and_paths_modified': False,
              'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Original dense masked feature formula versus selected formula, including empty/changing '
                       'and batch-dependent masks, full/factorized particle ports and all continuous input gradients. '
                       'No shared-network, dense-scene memory, GPU or training admission.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, indent=2))


if __name__ == '__main__':main()
