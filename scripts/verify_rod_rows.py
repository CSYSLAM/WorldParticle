"""Verify new rod residuals on authored geometry against pinned local kernels."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']

import numpy as np
import torch
import warp as wp

from newton._src.solvers.vbd import rigid_vbd_kernels as reference
from wp_vbd import math3d as so3
from wp_vbd.joint_history import compliant_coefficients
from wp_vbd.reference_tape import read_tape
from wp_vbd.rod_rows import RodContext, automatic_rho, coordinates, evaluate, rotate_pinned


@wp.kernel
def pinned_rows(poses: wp.array2d[wp.transform], previous: wp.array2d[wp.transform], anchors: wp.array2d[wp.transform], com: wp.array2d[wp.vec3], rest_bend: wp.array[wp.vec3], rest_twist: wp.array[float], effective: wp.array2d[float], linear: wp.array2d[float], damping: wp.array2d[float], friction_metric: wp.array[wp.vec3], dt: float, output: wp.array3d[float], strains: wp.array2d[float]):
    row, side = wp.tid()
    X_wp = poses[row, 0] * anchors[row, 0]
    X_wc = poses[row, 1] * anchors[row, 1]
    X_wp_prev = previous[row, 0] * anchors[row, 0]
    X_wc_prev = previous[row, 1] * anchors[row, 1]
    kl = wp.vec3(effective[row, 0], effective[row, 1], effective[row, 2])
    ka = wp.vec3(effective[row, 3], effective[row, 4], effective[row, 5])
    fl = wp.vec3(linear[row, 0], linear[row, 1], linear[row, 2])
    fa = wp.vec3(linear[row, 3], linear[row, 4], linear[row, 5])
    dl = wp.vec3(damping[row, 0], damping[row, 1], damping[row, 2])
    da = wp.vec3(damping[row, 3], damping[row, 4], damping[row, 5])
    force, torque, _ll, _al, _aa = reference.evaluate_rod_stretch_shear_force_hessian(X_wp, X_wc, X_wp_prev, X_wc_prev, poses[row, 0], poses[row, 1], com[row, 0], com[row, 1], side == 0, kl, wp.vec3(0.), fl, dl, True, dt)
    bend_torque, _ha, _kappa, _jac = reference.evaluate_rod_bend_twist_force_hessian_z(X_wp.q, X_wc.q, rest_bend[row], rest_twist[row], X_wp_prev.q, X_wc_prev.q, side == 0, ka, wp.vec3(0.), fa, friction_metric[row], wp.vec3(0.), da, True, dt)
    for axis in range(3):
        output[row, side, axis] = -force[axis]
        output[row, side, axis + 3] = -torque[axis] - bend_torque[axis]
    if side == 0:
        u = wp.quat_rotate_inv(X_wp.q, X_wc.p - X_wp.p)
        kappa = reference.compute_geometric_rod_kappa_cached_z(X_wp.q, X_wc.q, rest_bend[row], rest_twist[row])
        for axis in range(3):
            strains[row, axis] = u[axis]
            strains[row, axis + 3] = kappa[axis]


def check_tape(name):
    directory = ROOT / '.local/official_substeps_smoke' / name
    with np.load(directory / 'static.npz', allow_pickle=False) as archive:
        values = {key.removeprefix('solver0__'): torch.as_tensor(archive[key].copy()) for key in archive.files if archive[key].dtype.kind in 'biuf'}
    ids = torch.where(values['definition__joint_constraint_dim'] == 4)[0]
    starts = values['definition__joint_constraint_start'][ids].long()
    slots = starts[:, None] + torch.tensor([1, 1, 0, 2, 2, 3])
    parent, child = values['model__joint_parent'][ids].long(), values['model__joint_child'][ids].long()
    assert bool((parent >= 0).all())
    pair = torch.stack((parent, child), -1)
    anchor = torch.stack((values['model__joint_X_p'][ids], values['model__joint_X_c'][ids]), 1)
    com = values['model__body_com'][pair]
    ap, ac = anchor[:, 0, :3], anchor[:, 1, :3]
    qp, qc = anchor[:, 0, 3:], anchor[:, 1, 3:]
    kb = values['definition__joint_rod_rest_kb_local'][ids]
    twist = values['definition__joint_rod_rest_twist'][ids]
    material = values['definition__joint_material_k'][slots]
    damping = values['definition__joint_penalty_kd'][slots]
    maximum = 0.
    checked = 0
    finite_difference_error = 0.
    for index, (arrays, metadata) in enumerate(read_tape(directory)):
        if index not in (0, 11, 39, 59):
            continue
        poses = torch.from_numpy(arrays['output__body_q'])[pair]
        previous = torch.from_numpy(arrays['aux_before__body_q_prev'])[pair]
        if arrays['aux_before___rigid_pose_rebaseline_mask'].any():
            previous = torch.from_numpy(arrays['input__body_q'])[pair]
        x = poses[..., :3]
        q = poses[..., 3:]
        previous_x = previous[..., :3]
        previous_c = coordinates(previous_x, previous[..., 3:], ap, ac, qp, qc, kb, twist)
        initial = torch.cat((torch.from_numpy(arrays['aux_after__joint_C0_lin'])[ids], torch.from_numpy(arrays['aux_after__joint_C0_ang'])[ids]), -1)
        dual = torch.cat((torch.from_numpy(arrays['aux_after__joint_lambda_lin'])[ids], torch.from_numpy(arrays['aux_after__joint_lambda_ang'])[ids]), -1)
        rho = torch.from_numpy(arrays['aux_after__joint_rho'])[slots]
        computed_rho = automatic_rho(material, values['model__body_inv_mass'][pair], values['model__body_inv_inertia'][pair], metadata['dt'])
        torch.testing.assert_close(computed_rho, rho, rtol=2e-6, atol=1e-5)
        sigma = torch.from_numpy(arrays['aux_after__joint_sigma_start'])[ids]
        friction = torch.from_numpy(arrays['aux_after__joint_C_fric'])[ids]
        context = RodContext(material, rho, dual, initial, previous_c, damping, sigma, friction, metadata['dt'])
        with torch.no_grad():
            result = evaluate(x, q, com, ap, ac, qp, qc, kb, twist, context)
        s, effective, _ = compliant_coefficients(material, rho)
        linear = s * dual + torch.cat((torch.zeros_like(sigma), sigma), -1)
        def array(tensor, dtype):
            return wp.array(tensor.contiguous().numpy(), dtype=dtype, device='cpu')
        output = wp.zeros((len(ids), 2, 6), dtype=float, device='cpu')
        strains = wp.zeros((len(ids), 6), dtype=float, device='cpu')
        wp.launch(pinned_rows, (len(ids), 2), [array(poses, wp.transform), array(previous, wp.transform), array(anchor, wp.transform), array(com, wp.vec3), array(kb, wp.vec3), array(twist, float), array(effective, float), array(linear, float), array(damping, float), array(friction, wp.vec3), metadata['dt'], output, strains], device='cpu')
        expected = output.numpy()
        actual = result['residual'].numpy()
        maximum = max(maximum, float(np.abs(actual - expected).max()))
        np.testing.assert_allclose(actual, expected, rtol=8e-4, atol=3e-4)
        assert bool(result['in_domain'].all())
        # Different positive self metrics are allowed, but they must be finite
        # and PSD. The pinned isotropic-arm split is not our coupled GN block.
        assert float(torch.linalg.eigvalsh(result['blocks'].double()).min()) > -1e-2
        net_force = result['residual'][..., :3].sum(1)
        center = x + so3.rotate(q, com)
        torque = result['residual'][..., 3:] + torch.linalg.cross(center, result['residual'][..., :3])
        torch.testing.assert_close(net_force, torch.zeros_like(net_force), atol=1e-5, rtol=0)
        torch.testing.assert_close(torque.sum(1), torch.zeros_like(net_force), atol=1e-4, rtol=0)
        if index == 39:
            # Check the assembled wrench against directional differences of
            # the frozen incremental row potential at FP64 precision.
            cast = lambda value: value.double() if torch.is_tensor(value) else value
            from dataclasses import fields
            precise = RodContext(**{field.name: cast(getattr(context, field.name)) for field in fields(context)})
            xd, qd = x.double(), q.double()
            cd = com.double() + torch.tensor([[.013, -.021, .008], [-.007, .011, -.015]], dtype=torch.float64)
            torch.manual_seed(713)
            direction = torch.randn(*xd.shape[:-1], 6, dtype=torch.float64)
            def potential(step):
                qr = so3.multiply(so3.exp(step * direction[..., 3:]), qd)
                xr = xd + step * direction[..., :3] + (rotate_pinned(qd, cd) - rotate_pinned(qr, cd))
                c = coordinates(xr, qr, ap.double(), ac.double(), qp.double(), qc.double(), kb.double(), twist.double())
                return precise.terms(c)[2].sum()
            exact = evaluate(xd, qd, cd, ap.double(), ac.double(), qp.double(), qc.double(), kb.double(), twist.double(), precise)
            center = xd + rotate_pinned(qd, cd)
            total_torque = exact['residual'][..., 3:] + torch.linalg.cross(center, exact['residual'][..., :3])
            torch.testing.assert_close(total_torque.sum(1), torch.zeros_like(center[:, 0]), atol=2e-7, rtol=0)
            step = 2e-7
            difference = (potential(step) - potential(-step)) / (2 * step)
            analytic = (exact['residual'] * direction).sum()
            finite_difference_error = float((difference - analytic).abs() / analytic.abs().clamp_min(1))
            assert finite_difference_error < 2e-6, finite_difference_error
            staged = context.numeric_trial(result['coordinates'])
            assert staged.dual.data_ptr() != context.dual.data_ptr()
        checked += len(ids)
    return {'demo': name, 'rows_checked': checked, 'maximum_force_or_torque_difference': maximum, 'automatic_rho_matches': True, 'balanced_internal_wrenches': True, 'positive_self_metric': True, 'potential_directional_derivative_relative_error': finite_difference_error, 'nonzero_com_virtual_work_and_wrench_balance': True, 'numeric_trial_owns_its_dual': True}


def main():
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    torch.set_num_threads(2)
    results = [check_tape(name) for name in ('vbd.example_cable_bend_stiffness', 'vbd.example_cable_dahl_hysteresis')]
    report = {'status': 'PASS', 'results': results, 'scope': 'Local residuals and positive metrics on authored states; no complete new-model rod rollout or training admission yet.'}
    report['device'] = 'cpu'
    output = ROOT / 'reports/official_substeps/rod_rows_verification.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
