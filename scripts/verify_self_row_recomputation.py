"""Compare pure VF/EE recomputation after physical contexts have advanced."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    from wp_vbd import self_contact_rows as module
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(169)
    original = module._row_values
    counter = [0]

    def observed(*values):
        counter[0] += 1
        return original(*values)
    module._row_values = observed
    cases = []
    try:
        for compact in (False, True):
            branches = []
            for recompute in (False, True):
                counter[0] = 0
                owners = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5]])
                weights = torch.tensor([[[.25, .25, .5, 0.], [0., 0., 0., 1.]],
                                        [[.5, .5, 0., 0.], [0., 0., .5, .5]],
                                        [[.5, .5, 0., 0.], [0., 0., .5, .5]]], dtype=torch.float64)
                ports = PointPorts(owners, weights, torch.zeros(3, 2, dtype=torch.bool),
                                   torch.zeros(3, 2, 3, dtype=torch.float64),
                                   torch.zeros(8, dtype=torch.bool))
                snapshot = module.SelfPointContacts(ports, torch.tensor([[0., 0., 1.]]*3, dtype=torch.float64),
                                                    torch.full((3,), .2, dtype=torch.float64),
                                                    torch.tensor([9, 10, 10]))
                base = torch.tensor([[[-.5, -.5, 0.], [.5, -.5, 0.], [0., .5, 0.], [0., 0., .12],
                                      [-.5, 0., .3], [.5, 0., .3], [0., -.5, .4], [0., .5, .4]]], dtype=torch.float64)
                q = torch.zeros(1, 8, 4, dtype=torch.float64)
                q[..., 3] = 1.
                previous = base.clone()
                previous[:, [3, 6, 7]] += base.new_tensor([-.003, 0., .001])
                values = [base.clone(), q, torch.zeros(8, 3, dtype=torch.float64), previous,
                          torch.tensor([70., 40., 100.], dtype=torch.float64),
                          torch.tensor([1.7, .8, .5], dtype=torch.float64),
                          torch.tensor([1.2, .7, .9], dtype=torch.float64)]
                leaves = [value.requires_grad_() for value in values]
                x, q, com, past_x, ke, kd, mu = leaves
                zero = torch.zeros_like(x)
                past = State(past_x, q, zero, zero)
                objective = x.new_zeros(())
                outputs = []
                for offset in (0., .0005):
                    state = State(x+offset, q, zero, zero)
                    context = module.begin(snapshot, past, com, 1/60, ke, kd, mu, .02)
                    context.compact_frozen_contact_metric = compact
                    context.contact_row_checkpointing = recompute
                    result = module.rows(snapshot, state, com, context)
                    objective = objective+.1*result['residual'].square().sum()+result['normal_energy'].sum()+.03*result['point'].square().sum()
                    outputs.append(result)
                    # Later physical rounds replace these fields. A pure
                    # checkpoint must retain this call's explicit inputs.
                    context.start_point = torch.zeros_like(context.start_point)
                    context.dt = .9
                    context.stiffness = ke*3
                    context.damping = kd*7
                    context.friction = mu*11
                    context.epsilon = .7
                cache = getattr(ports, '_metric_selection_cache', None)
                objective.backward()
                assert getattr(ports, '_metric_selection_cache', None) is cache
                assert counter[0] >= 4 if recompute else counter[0] == 2
                assert all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in leaves)
                branches.append((outputs, [value.grad.clone() for value in leaves], counter[0]))
            first, second = branches
            for a, b in zip(first[0], second[0]):
                assert a.keys() == b.keys()
                for key, value in a.items():
                    if torch.is_tensor(value):
                        assert torch.equal(value, b[key]), key
                for key in ('ids', 'jacobian', 'weight'):
                    assert torch.equal(getattr(a['metric_term'], key), getattr(b['metric_term'], key)), key
            for a, b in zip(first[1], second[1]):
                assert torch.equal(a, b)
            cases.append({'compact_frozen_metric': compact, 'forward_evaluations': 2,
                          'eager_pure_row_calls': first[2], 'checkpoint_pure_row_calls': second[2],
                          'every_tensor_output_and_input_gradient_bitexact': True,
                          'later_context_changes_do_not_change_backward': True,
                          'metric_selection_cache_not_mutated_by_backward': True})
    finally:
        module._row_values = original
    paths = [ROOT/'src/wp_vbd/self_contact_rows.py', ROOT/'src/wp_vbd/self_contact_system.py']
    result = {'status': 'SELF_ROW_RECOMPUTATION_CPU_EQUIVALENCE_PASS', 'cases': cases,
              'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Local VF/EE physical rows, compact and full metrics, active and inactive rows, '
                       'closing friction, two later-mutated contexts and all continuous input gradients. '
                       'Full shared-network, geometry-query lifecycle and dense scene memory remain separate checks.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
