"""Check direct particle normal derivatives against dense rows and virtual work."""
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
    from wp_vbd import math3d as so3
    torch.set_num_threads(1)
    torch.manual_seed(108)
    cases = []
    rejected = []
    for dtype in (torch.float32, torch.float64):
        for label in ('particle_distinct', 'particle_repeated', 'rigid_material', 'empty'):
            batch, nodes = 2, 7
            body_mask = torch.zeros(nodes, dtype=torch.bool)
            body_mask[-1] = True
            if label == 'particle_distinct':
                owners = torch.tensor([[0, 1, 2, -1], [2, 3, 4, 5]])
            elif label == 'particle_repeated':
                owners = torch.tensor([[0, 0, 1, -1], [1, 2, 1, 2]])
            elif label == 'rigid_material':
                owners = torch.tensor([[6, 0, 1, 2]])
            else:
                owners = torch.empty(0, 4, dtype=torch.long)
            count = len(owners)
            weights = torch.rand(count, 2, 4, dtype=dtype)*(owners[:, None] >= 0)
            rigid = torch.zeros(count, 2, dtype=torch.bool)
            if label == 'rigid_material':
                rigid[:, 0] = True
                weights[:, 0] = 0
                weights[:, 0, 0] = 1
                weights[:, 1, 0] = 0
            weights /= weights.sum(-1, keepdim=True)
            ports = PointPorts(owners, weights, rigid, torch.randn(count, 2, 3, dtype=dtype)*.1, body_mask)
            x = torch.randn(batch, nodes, 3, dtype=dtype)
            q = so3.normalize(torch.randn(batch, nodes, 4, dtype=dtype))
            state = State(x, q, x*0, x*0)
            com = torch.randn(nodes, 3, dtype=dtype)*.1
            normal = torch.randn(count, 3, dtype=dtype)
            normal /= normal.norm(dim=-1, keepdim=True)
            jacobian = ports.geometry(state, com)[1]
            expected = torch.einsum('ri,brsij->brsj', normal, ports.relative_jacobian(jacobian))
            fast = label in ('particle_distinct', 'empty')
            if fast:
                def forbidden(*unused, **kwargs):
                    raise AssertionError('Particle normal derivative allocated full port geometry')
                ports.geometry = forbidden
            actual = ports.relative_normal_jacobian(state, com, normal)
            if fast:
                del ports.geometry
            assert torch.equal(actual, expected), (dtype, label)
            # Assemble by physical owner, independently of relative_jacobian's
            # repeated-slot coalescing, then check its action on a real twist.
            dense = actual.new_zeros(batch, count, nodes, 6)
            for row in range(count):
                for slot, owner in enumerate(owners[row].tolist()):
                    if owner >= 0:
                        dense[:, row, owner] += actual[:, row, slot]
            twist = torch.randn(batch, nodes, 6, dtype=dtype)*.2
            expected_work = (dense*twist[:, None]).sum((-1, -2))
            epsilon = 1e-3 if dtype == torch.float32 else 1e-6
            values = []
            for sign in (-1, 1):
                moved = State(x+sign*epsilon*twist[..., :3],
                              so3.normalize(so3.multiply(so3.exp(sign*epsilon*twist[..., 3:]), q)), x*0, x*0)
                point = ports.geometry(moved, com, jacobian=False)[0]
                values.append(((point[:, :, 1]-point[:, :, 0])*normal).sum(-1))
            work = (values[1]-values[0])/(2*epsilon)
            tolerance = 4e-4 if dtype == torch.float32 else 2e-9
            assert torch.allclose(work, expected_work, atol=tolerance, rtol=tolerance), (dtype, label)
            cases.append({'dtype':str(dtype), 'case':label, 'batch':batch, 'rows':count,
                          'normal_rows_bitexact_with_full_jacobian':True,
                          'full_geometry_forbidden_in_fast_path':fast,
                          'maximum_virtual_work_difference':float((work-expected_work).abs().max()) if count else 0.,
                          'virtual_work_absolute_relative_tolerance':tolerance})
            if label == 'particle_distinct' and dtype == torch.float64:
                bad_x = x.clone(); bad_x[0, 0, 0] = float('nan')
                bad_q = q.clone(); bad_q[:, -1] = 0
                for name, probe_state, probe_com, probe_normal in (
                    ('state_shape', State(x[:, :-1], q, x*0, x*0), com, normal),
                    ('com_shape', state, com[:-1], normal),
                    ('nonfinite_state', State(bad_x, q, x*0, x*0), com, normal),
                    ('degenerate_body_orientation', State(x, bad_q, x*0, x*0), com, normal),
                    ('nonfinite_com', state, com+float('nan'), normal),
                    ('normal_shape', state, com, normal[:, :2]),
                    ('normal_dtype', state, com, normal.float()),
                    ('nonfinite_normal', state, com, normal+float('nan')),
                ):
                    try:
                        ports.relative_normal_jacobian(probe_state, probe_com, probe_normal)
                    except ValueError:
                        rejected.append(name)
                    else:
                        raise AssertionError(name)
    result = {'status':'PARTICLE_NORMAL_JACOBIAN_DENSE_AND_VIRTUAL_WORK_PASS',
              'device':'cpu', 'cases':cases, 'invalid_cases_rejected':rejected,
              'new_optimizer_updates':0, 'new_training_admissions':0,
              'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                        (ROOT/'src/wp_vbd/contact_ports.py', ROOT/'src/wp_vbd/self_surface_collision.py')},
              'scope':'Same complete normal rows, no candidate filtering or material change. Pure distinct particle ports avoid both full endpoint Jacobians. Repeated or rigid owners preserve the full original contraction. Full-backbone GPU memory and rollout quality need separate verification.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
