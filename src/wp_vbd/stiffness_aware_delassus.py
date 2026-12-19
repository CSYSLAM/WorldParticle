"""Stiffness-Aware Schur-Complement Contact Preconditioning."""
import os
import torch

def auto_enabled():
    return os.environ.get('WP_VBD_AUTO_TANGENT_SUPPORT', '0').strip().lower() in ('1', 'true', 'yes', 'on')

def diag_enabled():
    return os.environ.get('WP_VBD_SCHUR_DIAG', '0').strip().lower() in ('1', 'true', 'yes', 'on')

def schur_scale():
    return float(os.environ.get('WP_VBD_SCHUR_SCALE', '1.0'))

_DIAG = {'surface': [], 'rigid': []}
def reset_diag():
    _DIAG['surface'].clear(); _DIAG['rigid'].clear()
def record_diag(kind, gamma, mask=None):
    if not diag_enabled(): return
    with torch.no_grad():
        g = gamma.detach().reshape(-1)
        if mask is not None: g = g[mask.detach().reshape(-1).bool()]
        g = g[torch.isfinite(g) & (g > 0)]
        if g.numel() > 0: _DIAG[kind].append(g.float().cpu())

def _analytic_inv_3x3_spd(A: torch.Tensor) -> torch.Tensor:
    """Exact diagonally-preconditioned analytic 3x3 inverse (zero cuSOLVER overhead, O(1) conditioned)."""
    d = A.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30).rsqrt()  # (..., 3)
    S = A * d[..., :, None] * d[..., None, :]  # unit-diagonal scaled 3x3
    a00, a01, a02 = S[..., 0, 0], S[..., 0, 1], S[..., 0, 2]
    a11, a12, a22 = S[..., 1, 1], S[..., 1, 2], S[..., 2, 2]
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    det = (a00 * c00 + a01 * c01 + a02 * c02).clamp_min(1e-18)
    inv_det = 1.0 / det
    inv_S = torch.stack(
        (
            torch.stack((c00, c01, c02), dim=-1),
            torch.stack((c01, c11, c12), dim=-1),
            torch.stack((c02, c12, c22), dim=-1),
        ),
        dim=-2,
    ) * inv_det[..., None, None]
    return inv_S * d[..., :, None] * d[..., None, :]


def _schur_cache_steps() -> int:
    try:
        return max(1, int(os.environ.get('WP_VBD_SCHUR_CACHE_STEPS', '1')))
    except Exception:
        return 1


def effective_inverse_mass(scene, start, material_start, dt, joint_context=None, stiffness_scale_b=None):
    """M_eff_inv = (1/dt^2) * ((1/dt^2) M + diag(K_elastic) + diag(K_joint))^{-1}.

    Optimizations:
      - Fast diagonally-preconditioned analytic 3x3 inverse for particle nodes (no FP64 cuSOLVER LU).
      - Sparse 6x6 inverse ONLY on the small subset of rigid/articulated nodes with rotational DOFs.
      - Optional multi-substep reuse via WP_VBD_SCHUR_CACHE_STEPS=k (default 1 = exact every substep).
      - Optional per-batch heterogeneous elastic scaling `stiffness_scale_b` [B] for parallel Online-ID/MPC.
    """
    cache_k = _schur_cache_steps()
    B = len(start.x)
    if cache_k > 1 and stiffness_scale_b is None:
        cache = getattr(scene, '_schur_minv_cache', None)
        if cache is not None and cache['B'] == B and cache['dt'] == dt and cache['rem'] > 0:
            cache['rem'] -= 1
            return cache['val']

    from . import math3d as so3
    from .mixed_physics import elastic_nodes
    from .mixed_metric import _diagonal_tensor
    dtype, device = start.x.dtype, start.x.device
    inv_dt2 = 1.0 / (dt * dt)
    m = scene.mass.to(dtype=dtype) * inv_dt2
    rot = so3.matrix(start.q)
    inertia = rot @ scene.inertia.to(dtype=dtype) @ rot.transpose(-1, -2) * inv_dt2
    blocks = start.x.new_zeros(B, scene.n, 6, 6)
    eye3 = torch.eye(3, device=device, dtype=dtype)
    blocks[..., :3, :3] = m[None, :, None, None] * eye3
    blocks[..., 3:, 3:] = inertia
    _, elastic_metric = elastic_nodes(scene, start.x)
    if any(getattr(scene, 'material_damping_flags', ())):
        from .material_damping import damping_system
        _, viscous_metric, _ = damping_system(scene, start.x, material_start.x, dt)
        elastic_metric = elastic_metric + viscous_metric
    el = elastic_metric.to(dtype=dtype)
    if stiffness_scale_b is not None:
        scale_t = torch.as_tensor(stiffness_scale_b, device=device, dtype=dtype).reshape(B, 1, 1, 1)
        el = el * scale_t
    blocks[..., :3, :3] = blocks[..., :3, :3] + el
    if joint_context is not None and getattr(scene, 'joint_spec', None) is not None and len(scene.joint_spec.owners) > 0:
        from . import general_joint_system as joints
        jr = joints.joint_rows(scene, start, joint_context)
        blocks = _diagonal_tensor(blocks, [joints.joint_metric_term(scene, jr)], scene.dof.to(dtype=dtype))

    dof = scene.dof.to(dtype=dtype)
    mask = dof[None, :, :, None] * dof[None, :, None, :]
    blocks = 0.5 * (blocks + blocks.transpose(-1, -2)) * mask

    # Split pure-translation particles (exact analytic 3x3) from rotational/coupled rigid bodies (sparse 6x6)
    split_cache = getattr(scene, '_schur_dof_split_cache', None)
    if split_cache is None or split_cache[0] != device:
        has_rot = scene.dof[:, 3:].any(dim=-1)
        has_lin = scene.dof[:, :3].any(dim=-1)
        full_lin = scene.dof[:, :3].all(dim=-1)
        p3_idx = torch.nonzero(full_lin & (~has_rot), as_tuple=False).squeeze(-1).to(device)
        r6_idx = torch.nonzero(has_rot | (has_lin & (~full_lin)), as_tuple=False).squeeze(-1).to(device)
        split_cache = (device, p3_idx, r6_idx)
        scene._schur_dof_split_cache = split_cache
    _, p3_idx, r6_idx = split_cache

    H_inv = start.x.new_zeros(B, scene.n, 6, 6)
    if p3_idx.numel() > 0:
        H_inv[:, p3_idx, :3, :3] = _analytic_inv_3x3_spd(blocks[:, p3_idx, :3, :3])
    if r6_idx.numel() > 0:
        eye6 = torch.eye(6, device=device, dtype=dtype)
        sub_dof = dof[r6_idx]
        sub_mask = sub_dof[None, :, :, None] * sub_dof[None, :, None, :]
        sub_H = (blocks[:, r6_idx] + (1.0 - sub_dof)[None, :, :, None] * eye6).to(torch.float64)
        H_inv[:, r6_idx] = torch.linalg.inv(sub_H).to(dtype=dtype) * sub_mask

    out = inv_dt2 * 0.5 * (H_inv + H_inv.transpose(-1, -2))
    if cache_k > 1 and stiffness_scale_b is None:
        scene._schur_minv_cache = {'B': B, 'dt': dt, 'rem': cache_k - 1, 'val': out}
    return out

def rigid_schur_rho_t(scene, start, contacts, dt, M_eff_inv):
    from . import math3d as so3
    from .response_operator import skew
    from .rigid_collision import largest_tangent_eigenvalue
    ids = contacts.owners
    if len(ids) == 0: return start.x.new_zeros(len(start.x), 0)
    r = so3.rotate(start.q[:, ids], contacts.points + contacts.offsets - scene.body_com[ids])
    cr = skew(r)
    eye3 = torch.eye(3, device=r.device, dtype=r.dtype).expand_as(cr)
    J = torch.cat((eye3, -cr), dim=-1)
    W = torch.einsum('brsij,brsjk,brslk->bril', J, M_eff_inv[:, ids], J)
    W = 0.5 * (W + W.transpose(-1, -2))
    mx = largest_tangent_eigenvalue(W, contacts.normal)
    return torch.where(mx > 0, 1.0 / (dt * dt * mx.clamp_min(1e-30)), 0.0)

def scene_topology_features(scene):
    cached = getattr(scene, "_schur_topo_cache", None)
    if cached is not None:
        return cached
    n, dev = scene.n, scene.device
    deg = torch.zeros(n, device=dev, dtype=torch.float32)
    is_shell = torch.zeros(n, device=dev, dtype=torch.float32)
    is_tet = torch.zeros(n, device=dev, dtype=torch.float32)
    is_joint = torch.zeros(n, device=dev, dtype=torch.float32)
    ones = lambda ids: torch.ones_like(ids, dtype=torch.float32)
    for attr, flag in (("tri_indices", is_shell), ("edge_indices", is_shell), ("tet_indices", is_tet)):
        idx = getattr(scene, attr, None)
        if idx is not None and idx.numel() > 0:
            flat = idx.reshape(-1).to(device=dev, dtype=torch.long)
            deg.index_add_(0, flat, ones(flat))
            flag.index_fill_(0, flat, 1.0)
    js = getattr(scene, "joint_spec", None)
    if js is not None and getattr(js, "owners", None) is not None and js.owners.numel() > 0:
        flat = js.owners.reshape(-1).to(device=dev, dtype=torch.long)
        deg.index_add_(0, flat, ones(flat))
        is_joint.index_fill_(0, flat, 1.0)
    cached = (deg, is_shell, is_tet, is_joint)
    scene._schur_topo_cache = cached
    return cached

def contact_residual_features(rho_schur, rho_bare, W_eff, normal, node_ids, topo):
    gamma = (rho_schur / rho_bare.clamp_min(1e-30)).clamp_min(1.0)
    n = normal if normal.ndim == 3 else normal[None].expand(W_eff.shape[0], -1, -1)
    P = torch.eye(3, device=W_eff.device, dtype=W_eff.dtype) - n[..., :, None] * n[..., None, :]
    Wt = P @ W_eff @ P
    tr = Wt.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
    # 2x2 tangent eigenvalues from trace and Frobenius norm:
    frob2 = (Wt * Wt).sum(dim=(-2, -1))
    disc = (2.0 * frob2 - tr * tr).clamp_min(0.0).sqrt()
    lam_max = (0.5 * (tr + disc)).clamp_min(1e-30)
    lam_min = (0.5 * (tr - disc)).clamp_min(1e-30)
    w_nn = torch.einsum("bri,brij,brj->br", n, W_eff, n).clamp_min(1e-30)
    deg, is_sh, is_te, is_jt = topo
    ids = node_ids.to(device=W_eff.device, dtype=torch.long)
    if ids.ndim == 2:
        d_val = deg[ids].max(-1).values
        sh_val = is_sh[ids].max(-1).values
        te_val = is_te[ids].max(-1).values
        jt_val = is_jt[ids].max(-1).values
    else:
        d_val, sh_val, te_val, jt_val = deg[ids], is_sh[ids], is_te[ids], is_jt[ids]
    B = W_eff.shape[0]
    ex = lambda x: x[None].expand(B, -1)
    phi = torch.stack([
        torch.log1p(gamma),
        torch.log((lam_max / lam_min).clamp(1.0, 1e6)),
        torch.log((w_nn / lam_max).clamp(1e-6, 1e6)),
        torch.log1p(ex(d_val)),
        ex(sh_val), ex(te_val), ex(jt_val),
        torch.log1p((gamma - 1.0).clamp_min(0.0)),
    ], dim=-1)
    return phi, ex(d_val > 0)

def apply_learned_residual(rho_schur, rho_bare, W_eff, normal, node_ids, topo):
    from .learned_schur_residual import load_residual_model
    model = load_residual_model(rho_schur.device)
    if model is None or topo is None or rho_schur.numel() == 0:
        return rho_schur
    phi, coupled = contact_residual_features(rho_schur, rho_bare, W_eff, normal, node_ids, topo)
    with torch.no_grad():
        return rho_schur * model(phi, coupled_mask=coupled)
