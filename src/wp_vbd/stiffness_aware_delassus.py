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

def effective_inverse_mass(scene, start, material_start, dt, joint_context=None):
    """M_eff_inv = (1/dt^2) * ((1/dt^2) M + diag(K_elastic) + diag(K_joint))^{-1}."""
    from . import math3d as so3
    from .mixed_physics import elastic_nodes
    from .mixed_metric import _diagonal_tensor
    dtype, device = start.x.dtype, start.x.device
    inv_dt2 = 1.0 / (dt * dt)
    m = scene.mass.to(dtype=dtype) * inv_dt2
    rot = so3.matrix(start.q)
    inertia = rot @ scene.inertia.to(dtype=dtype) @ rot.transpose(-1, -2) * inv_dt2
    blocks = start.x.new_zeros(len(start.x), scene.n, 6, 6)
    eye3 = torch.eye(3, device=device, dtype=dtype)
    blocks[..., :3, :3] = m[None, :, None, None] * eye3
    blocks[..., 3:, 3:] = inertia
    _, elastic_metric = elastic_nodes(scene, start.x)
    if any(getattr(scene, 'material_damping_flags', ())):
        from .material_damping import damping_system
        _, viscous_metric, _ = damping_system(scene, start.x, material_start.x, dt)
        elastic_metric = elastic_metric + viscous_metric
    blocks[..., :3, :3] = blocks[..., :3, :3] + elastic_metric.to(dtype=dtype)
    if joint_context is not None and getattr(scene, 'joint_spec', None) is not None and len(scene.joint_spec.owners) > 0:
        from . import general_joint_system as joints
        jr = joints.joint_rows(scene, start, joint_context)
        blocks = blocks + _diagonal_tensor(scene, len(start.x), [joints.joint_metric_term(scene, jr)])
    dof = scene.dof.to(dtype=dtype)
    mask = dof[None, :, :, None] * dof[None, :, None, :]
    blocks = 0.5 * (blocks + blocks.transpose(-1, -2)) * mask
    eye6 = torch.eye(6, device=device, dtype=dtype)
    H64 = (blocks + (1.0 - dof)[None, :, :, None] * eye6).to(torch.float64)
    H_inv = torch.linalg.inv(H64).to(dtype=dtype) * mask
    return inv_dt2 * 0.5 * (H_inv + H_inv.transpose(-1, -2))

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
