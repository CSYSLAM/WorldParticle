"""Cached reference-mass geometric modes, with no energy/Hessian algebra."""
from dataclasses import dataclass
import math

import torch

from . import math3d as so3


@dataclass
class GeometricPlan:
    ids: torch.Tensor
    basis: torch.Tensor
    weight: torch.Tensor
    frame_ids: tuple[int, int, int] | None
    reference_frame: torch.Tensor
    body_root: int | None


def _frame(points):
    a = points[..., 1, :] - points[..., 0, :]
    z = torch.linalg.cross(a, points[..., 2, :] - points[..., 0, :])
    x = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.stack((x, torch.linalg.cross(z, x), z), -1)


def prepare(scene):
    """One CPU preprocessing pass per static geometry/DOF version."""
    plans = []
    rest = scene.rest_x.detach().double().cpu()
    mass = scene.mass.detach().double().cpu()
    dof = scene.dof.cpu()
    objects = scene.object_id.cpu()
    movable = scene.movable.cpu()
    eye = torch.eye(3, dtype=torch.float64)
    for label in torch.unique(objects[movable]).tolist():
        ids = torch.where((objects == label) & movable)[0]
        points = rest[ids]
        center = (points * mass[ids, None]).sum(0) / mass[ids].sum().clamp_min(1e-12)
        offset = (points - center) / scene.length
        raw = torch.zeros(len(ids), 6, 18, dtype=torch.float64)
        raw[:, :3, :3] = eye
        for i in range(3):
            raw[:, :3, 3+i] = torch.linalg.cross(eye[i].expand_as(offset), offset)
            raw[:, 3:, 3+i] = eye[i] / scene.length
            for j in range(3):
                raw[:, i, 6+3*i+j] = offset[:, j]
        raw[:, 3:, 15:18] = eye / scene.length
        raw *= dof[ids, :, None]
        # An isotropic *reference* angular metric commutes with transported
        # rotation. It is deliberately not the physical anisotropic Hessian.
        inertia = scene.inertia.detach().double().cpu()[ids].diagonal(dim1=-2, dim2=-1).sum(-1) / 3
        weight = torch.cat((mass[ids, None].expand(-1, 3), inertia[:, None].expand(-1, 3)), -1)
        weight = torch.where(dof[ids], weight.clamp_min(1e-12), 0.)
        weighted = (raw * weight.sqrt()[..., None]).flatten(0, 1)
        u, singular, _ = torch.linalg.svd(weighted, full_matrices=False)
        keep = singular > singular.amax().clamp_min(1e-30) * 1e-10
        basis = u[:, keep].reshape(len(ids), 6, -1) / weight.sqrt().clamp_min(1e-12)[..., None]
        basis *= dof[ids, :, None]
        body = ids[scene.body.cpu()[ids]]
        root = int(body[0]) if len(body) else None
        frame_ids = None
        reference = eye
        if root is not None:
            reference = so3.matrix(scene.rest_q[root].detach().double().cpu())
        elif len(ids) >= 3:
            first = 0
            second = int((points-points[first]).square().sum(-1).argmax())
            axis = points[second]-points[first]
            cross = torch.linalg.cross(axis.expand_as(points), points-points[first]).square().sum(-1)
            third = int(cross.argmax())
            if float(cross[third]) > 1e-20:
                frame_ids = tuple(int(ids[i]) for i in (first, second, third))
                reference = _frame(rest[list(frame_ids)])
        plans.append(GeometricPlan(ids.to(scene.device), basis.to(scene.device), weight.to(scene.device),
                                   frame_ids, reference.to(scene.device), root))
    return plans


def split_response(scene, state, local, latent, gain_head,*,gain_limit=2.,plans=None):
    tensors=(scene.rest_x,scene.rest_q,scene.mass,scene.inertia,scene.dof,scene.movable,scene.object_id)
    version = (id(scene), int(getattr(scene, 'static_geometry_generation', 0)),
               tuple((id(value),value._version) for value in tensors))
    if plans is None and getattr(scene, '_direct_geometric_version', None) != version:
        scene._direct_geometric_plans = prepare(scene)
        scene._direct_geometric_version = version
    result = local
    for plan in (scene._direct_geometric_plans if plans is None else plans):
        with torch.no_grad():
            frame = None
            if plan.body_root is not None:
                frame = so3.matrix(state.q[:, plan.body_root].detach()).double()
            elif plan.frame_ids is not None:
                frame = _frame(state.x[:, list(plan.frame_ids)].detach()).double()
            rotation = torch.eye(3, device=local.device, dtype=torch.float64)[None].expand(len(local), -1, -1)
            if frame is not None:
                rotation = frame @ plan.reference_frame.T
            basis = plan.basis[None].expand(len(local), -1, -1, -1)
            basis = torch.cat((torch.einsum('bij,bnjk->bnik', rotation, basis[..., :3, :]),
                               torch.einsum('bij,bnjk->bnik', rotation, basis[..., 3:, :])), -2)
            basis = basis * scene.dof[plan.ids][None, :, :, None]
        value = local[:, plan.ids].double()
        coefficient = torch.einsum('bnck,bnc,nc->bk', basis, value, plan.weight)
        global_part = torch.einsum('bnck,bk->bnc', basis, coefficient)
        pooled = latent[:, plan.ids].mean(1)
        raw=gain_head(pooled)
        gain = (2*raw.sigmoid() if gain_limit==2. else (math.log(gain_limit)*raw.tanh()).exp()).double()
        # delta = Q*a + (u-Pu), a learned from the same shared latent and
        # its local learned field. No H metric or inverse fixes amplitude.
        corrected = value + (gain[:, :, None]-1) * global_part
        result = result.index_copy(1, plan.ids, corrected.to(local.dtype))
    return result
