"""Diagnose relation-space blindness on synthetic SPD systems, without VBD.

Dense matrices are ONLY tiny oracle fixtures in this script. The candidate
operator uses callbacks and <=6x6 solves, and is not yet a trained simulator.
"""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch

from wp_vbd.coarse_response import balanced_galerkin_response, rigid_component_modes


def main():
    torch.set_num_threads(2)
    torch.manual_seed(20261030)
    dtype = torch.float64
    chain_records = []
    for count in (8, 32, 128):
        incidence = torch.zeros(count - 1, count, dtype=dtype)
        rows = torch.arange(count - 1)
        incidence[rows, rows] = -1
        incidence[rows, rows + 1] = 1
        for stiffness in (1e2, 1e4, 1e6):
            h = torch.eye(count, dtype=dtype) + stiffness * incidence.T @ incidence
            inverse_diagonal = 1 / h.diagonal()
            modes = torch.ones(1, count, 1, 1, dtype=dtype)
            rhs = torch.ones(1, count, 1, dtype=dtype)
            metric = lambda value: torch.einsum('ij,bjdq->bidq', h, value)
            local = lambda value: value * inverse_diagonal[None, :, None, None]
            apply = lambda r: balanced_galerkin_response(r, modes, local, metric)
            # For ANY relation A, J^T A J annihilates this uniform residual.
            invisible = float((incidence @ rhs[0, :, 0]).abs().max())
            plain = torch.zeros_like(rhs)
            candidate = torch.zeros_like(rhs)
            for _ in range(4):
                plain = plain + local((rhs - metric(plain[..., None])[..., 0])[..., None])[..., 0]
                candidate = candidate + apply(rhs - metric(candidate[..., None])[..., 0])
            plain_error = float((plain - rhs).norm() / rhs.norm())
            candidate_error = float((candidate - rhs).norm() / rhs.norm())
            assert invisible == 0 and candidate_error < 1e-8
            chain_records.append({'nodes': count, 'stiffness_to_inertia': stiffness,
                                  'relation_residual': invisible,
                                  'local_four_step_relative_error': plain_error,
                                  'balanced_six_or_fewer_mode_four_step_relative_error': candidate_error})

    # Three-dimensional non-collinear particles: all six infinitesimal common
    # rigid modes have exact translations/rotations on this linearized metric.
    position = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]], dtype=dtype)
    dof = torch.zeros(4, 6, dtype=torch.bool)
    dof[:, :3] = True
    modes = rigid_component_modes(position, position.mean(1, keepdim=True), dof)[..., :3, :]
    jacobian = torch.zeros(6, 4, 3, dtype=dtype)
    row = 0
    for a in range(4):
        for b in range(a + 1, 4):
            normal = position[0, b] - position[0, a]
            normal = normal / normal.norm()
            jacobian[row, a] = -normal
            jacobian[row, b] = normal
            row += 1
    j = jacobian.flatten(1)
    h = torch.eye(12, dtype=dtype) + 1e4 * j.T @ j
    blocks = torch.stack([h[3*i:3*i+3, 3*i:3*i+3] for i in range(4)])
    inverse_blocks = torch.linalg.inv(blocks)

    def apply(r, z=modes, matrix=h, local_blocks=inverse_blocks):
        metric = lambda v: (matrix @ v.flatten(1, 2)).reshape_as(v)
        local = lambda v: torch.einsum('nij,bnjq->bniq', local_blocks, v)
        return balanced_galerkin_response(r, z, local, metric)

    r = torch.randn(1, 4, 3, dtype=dtype, requires_grad=True)
    s = torch.randn_like(r)
    pr, ps = apply(r), apply(s)
    symmetry = float(((r * ps).sum() - (s * pr).sum()).detach().abs())
    assert symmetry < 1e-10 and float((r * pr).sum().detach()) > 0
    zero = apply(torch.zeros_like(r))
    assert torch.count_nonzero(zero) == 0
    coefficients = torch.randn(1, 6, dtype=dtype)
    expected = torch.einsum('bndq,bq->bnd', modes, coefficients)
    rhs = (h @ expected.flatten(1).T).T.reshape_as(expected)
    mode_error = float((apply(rhs) - expected).abs().max())
    assert mode_error < 1e-9
    pr.square().sum().backward()
    assert torch.isfinite(r.grad).all()

    permutation = torch.tensor([2, 0, 3, 1])
    indices = (3 * permutation[:, None] + torch.arange(3)).flatten()
    permuted = apply(r.detach()[:, permutation], modes[:, permutation], h[indices][:, indices], inverse_blocks[permutation])
    permutation_error = float((permuted[:, torch.argsort(permutation)] - pr.detach()).abs().max())
    assert permutation_error < 1e-10

    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))
    rotate_all = torch.block_diag(*([rotation] * 4))
    rotated_modes = torch.einsum('ij,bnjq->bniq', rotation, modes)
    rotated = apply(r.detach() @ rotation.T, rotated_modes, rotate_all @ h @ rotate_all.T,
                    rotation @ inverse_blocks @ rotation.T)
    rotation_error = float((rotated - pr.detach() @ rotation.T).abs().max())
    assert rotation_error < 1e-9

    # Batch a second isolated component; changing it cannot change the first.
    batch_modes = modes.expand(2, -1, -1, -1)
    together = apply(torch.cat((r.detach(), s)), batch_modes)
    changed = apply(torch.cat((r.detach(), 100*s)), batch_modes)
    isolation_error = float((together[:1] - changed[:1]).abs().max())
    assert isolation_error == 0
    # Fixed rows must remain zero after both projections and the local solve.
    fixed_dof = dof.clone(); fixed_dof[0] = False
    fixed_modes = rigid_component_modes(position, position.mean(1, keepdim=True), fixed_dof)[..., :3, :]
    fixed_blocks = inverse_blocks.clone(); fixed_blocks[0] = 0
    fixed_response = apply(r.detach(), fixed_modes, h, fixed_blocks)
    assert torch.count_nonzero(fixed_response[:, 0]) == 0
    singular_rejected = False
    try:
        apply(r.detach(), torch.zeros_like(modes))
    except torch.linalg.LinAlgError:
        singular_rejected = True
    assert singular_rejected

    report = {'status': 'ALGEBRA_PROBE_PASS', 'chain_diagnostics': chain_records,
              'six_rigid_modes_exactness_error': mode_error, 'symmetry_error': symmetry,
              'zero_residual_response': float(zero.abs().max()),
              'permutation_error': permutation_error, 'rotation_covariance_error': rotation_error,
              'separate_component_isolation_error': isolation_error,
              'finite_residual_gradient': True, 'fixed_response_rows_zero': True,
              'singular_coarse_basis_rejected': singular_rejected,
              'newton_or_teacher_used': False,
              'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (Path(__file__).resolve(), ROOT/'src/wp_vbd/coarse_response.py')},
              'scope': 'Tiny linear SPD fixtures and <=6-mode callback operator only. Not trained, not connected to the live solver, not proof of coupled-contact performance or whole-step momentum.'}
    output = ROOT / 'reports/architecture_v2/coarse_modes.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
