"""Compare local history laws with independent functions in pinned Newton."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']

import numpy as np
import torch
import warp as wp

from newton._src.solvers.vbd import rigid_vbd_kernels as reference
from wp_vbd.joint_history import DahlMemory, begin_dahl, commit_dahl, compliant_coefficients, compliant_dual_step, compliant_force_terms, dahl_axis_step, unwrap_hinge


@wp.kernel
def reference_rows(inputs: wp.array2d[float], outputs: wp.array2d[float]):
    i = wp.tid()
    k, rho, dual, residual = inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3]
    s, ke, a = reference._compliant_alm_coefficients(k, rho)
    outputs[i, 0] = s
    outputs[i, 1] = ke
    outputs[i, 2] = a
    outputs[i, 3] = reference._alm_relaxed_ascent(dual, residual, k, rho)
    force_k, force_lambda = reference._material_force_terms(rho, k, dual, 1)
    outputs[i, 4] = force_k * residual + force_lambda


@wp.kernel
def reference_dahl(inputs: wp.array2d[float], outputs: wp.array2d[float]):
    i = wp.tid()
    stress, direction = reference._advance_dahl_axis(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3], inputs[i, 4])
    outputs[i, 0] = stress
    outputs[i, 1] = direction
    outputs[i, 2] = reference._unwrap_hinge_angle(inputs[i, 5], inputs[i, 6])


def main():
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    rng = np.random.default_rng(20261103)
    k = np.r_[0., -1., 1., 1e30, 1e-30, 1e30, 1., 10 ** rng.uniform(-12, 12, 128)].astype(np.float32)
    rho = np.r_[1., 1., 0., 1e30, 1e30, 1e-30, -1., 10 ** rng.uniform(-12, 12, 128)].astype(np.float32)
    dual = rng.uniform(-2, 2, len(k)).astype(np.float32)
    residual = rng.uniform(-.1, .1, len(k)).astype(np.float32)
    data = np.stack((k, rho, dual, residual), -1)
    output = wp.zeros((len(k), 5), dtype=float, device='cpu')
    wp.launch(reference_rows, len(k), [wp.array(data, dtype=float, device='cpu'), output], device='cpu')
    k, rho, dual, residual = map(torch.from_numpy, (k, rho, dual, residual))
    s, ke, a = compliant_coefficients(k, rho)
    fk, fl = compliant_force_terms(k, rho, dual)
    actual = torch.stack((s, ke, a, compliant_dual_step(dual, residual, k, rho), fk * residual + fl), -1).numpy()
    expected = output.numpy()
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-7)
    # The material fixed point is lambda=K*C. Iterating numeric duals at a
    # frozen residual must approach that force, including retired rows.
    material = torch.tensor([0., 1., 1e5])
    support = torch.tensor([1., 9., 9e5])
    c = torch.tensor([.2, -.1, .03])
    lam = torch.tensor([7., 0., 0.])
    for _ in range(16):
        lam = compliant_dual_step(lam, c, material, support)
    torch.testing.assert_close(lam, material * c)
    delta = np.r_[0., 1e-7, -1e-7, 1e-6, -1e-6, rng.uniform(-.1, .1, 128)].astype(np.float32)
    previous_delta = rng.uniform(-.1, .1, len(delta)).astype(np.float32)
    previous_stress = rng.uniform(-1, 1, len(delta)).astype(np.float32)
    envelope = rng.uniform(1, 5, len(delta)).astype(np.float32)
    tau = rng.uniform(.02, .2, len(delta)).astype(np.float32)
    angle = rng.uniform(-np.pi, np.pi, len(delta)).astype(np.float32)
    winding = rng.uniform(-40 * np.pi, 40 * np.pi, len(delta)).astype(np.float32)
    angle[:4] = [0., 0., np.pi, -np.pi]
    winding[:4] = [np.pi, -np.pi, 0., 0.]
    data = np.stack((delta, previous_delta, previous_stress, envelope, tau, angle, winding), -1)
    output = wp.zeros((len(delta), 3), dtype=float, device='cpu')
    wp.launch(reference_dahl, len(delta), [wp.array(data, dtype=float, device='cpu'), output], device='cpu')
    stress, direction = dahl_axis_step(*(torch.from_numpy(v) for v in (delta, previous_delta, previous_stress, envelope, tau)))
    actual = torch.stack((stress, direction, unwrap_hinge(torch.from_numpy(angle), torch.from_numpy(winding))), -1).numpy()
    np.testing.assert_allclose(actual, output.numpy(), rtol=3e-6, atol=2e-6)
    # Reset, disabled modes, restart and discarded trial lifecycle.
    memory = DahlMemory(torch.tensor([[.1, -.2, 3.13]], dtype=torch.float64), torch.tensor([[.02, -.03, .01]], dtype=torch.float64), torch.tensor([[.1, .2, -.1]], dtype=torch.float64))
    saved = memory.snapshot()
    stiffness = torch.tensor([[20., 20., 10.]], dtype=torch.float64)
    eps, tau = torch.tensor([.05], dtype=torch.float64), torch.tensor([.02], dtype=torch.float64)
    enabled, reset = torch.tensor([True]), torch.tensor([False])
    frozen, _, _ = begin_dahl(memory, memory.kappa, stiffness, eps, tau, enabled, reset)
    end = torch.tensor([[.13, -.22, -3.13]], dtype=torch.float64)
    candidate = commit_dahl(frozen, end, stiffness, eps, tau, enabled)
    assert abs(float(candidate.increment[0, 2])) < .03
    for key in ('kappa', 'increment', 'stress'):
        assert torch.equal(getattr(memory, key), getattr(saved, key))
    restarted = commit_dahl(saved, end, stiffness, eps, tau, enabled)
    assert torch.equal(candidate.stress, restarted.stress)
    rebased, sigma, tangent = begin_dahl(memory, end, stiffness, eps, tau, enabled, torch.tensor([True]))
    assert torch.equal(rebased.kappa, end) and torch.count_nonzero(rebased.increment) == 0 and torch.count_nonzero(sigma) == 0
    torch.testing.assert_close(tangent, stiffness * eps[:, None] / tau[:, None])
    disabled = commit_dahl(frozen, end, stiffness, eps, tau, torch.tensor([False]))
    assert torch.count_nonzero(disabled.stress) == 0 and torch.count_nonzero(disabled.increment) == 0
    assert not torch.equal(candidate.stress, commit_dahl(DahlMemory(saved.kappa, saved.increment, torch.zeros_like(saved.stress)), end, stiffness, eps, tau, enabled).stress)
    report = {'status': 'PASS', 'alm_cases': len(k), 'dahl_and_winding_cases': len(delta), 'retired_rows_clear_duals': True, 'overflow_stable_coefficients': True, 'finite_material_fixed_point': True, 'twist_branch_crossing': True, 'half_turn_winding_ties_match': True, 'reset_and_disabled_lifecycle': True, 'discarded_trial_preserves_accepted_memory': True, 'snapshot_restart_exact': True, 'dropping_history_changes_result': True, 'scope': 'Independent pinned Warp scalar laws and functional lifecycle; not complete joint/contact dynamics or demo training admission.'}
    report['device'] = 'cpu'
    directory = ROOT / 'reports/official_substeps'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'joint_history_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
