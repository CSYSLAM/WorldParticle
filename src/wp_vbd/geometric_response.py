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
    particle_projection: tuple[torch.Tensor, torch.Tensor] | None = None

    def __post_init__(self):
        self.frame_index = (None if self.frame_ids is None
                            else torch.tensor(self.frame_ids, dtype=torch.long, device=self.ids.device))


@dataclass
class RigidGeometricBatch:
    ids: torch.Tensor
    basis: torch.Tensor
    weight: torch.Tensor
    reference_frame: torch.Tensor

    @classmethod
    def from_plans(cls, plans):
        if len(plans) < 2 or any(len(plan.ids) != 1 or plan.body_root is None
                            or plan.basis.shape[-1] != plans[0].basis.shape[-1] for plan in plans):
            return None
        return cls(torch.cat([plan.ids for plan in plans]),
                   torch.cat([plan.basis for plan in plans]),
                   torch.cat([plan.weight for plan in plans]),
                   torch.stack([plan.reference_frame for plan in plans]))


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
        particle_projection = None
        if (getattr(scene, 'metadata', {}).get('contract_particle_geometric_readout', False) and root is None
                and bool(dof[ids, :3].all()) and not bool(dof[ids, 3:].any())):
            columns = basis[:, :3].reshape(3 * len(ids), -1).contiguous()
            weighted = columns * weight[:, :3].reshape(-1, 1)
            particle_projection = columns.to(scene.device), weighted.to(scene.device)
        plans.append(GeometricPlan(ids.to(scene.device), basis.to(scene.device), weight.to(scene.device),
                                   frame_ids, reference.to(scene.device), root, particle_projection))
    return plans


def _gain(raw, limit):
    return (2 * raw.sigmoid() if limit == 2. else (math.log(limit) * raw.tanh()).exp()).double()


def _split_rigid_batch(scene, state, local, latent, gain_head, gain_limit, batch):
    ids = batch.ids
    with torch.no_grad():
        frame = so3.matrix(state.q[:, ids].detach()).double()
        rotation = frame @ batch.reference_frame.transpose(-1, -2)
        basis = torch.cat((rotation @ batch.basis[..., :3, :],
                           rotation @ batch.basis[..., 3:, :]), -2)
        basis = basis * scene.dof[ids][None, :, :, None]
    value = local[:, ids].double()
    coefficient = torch.einsum('bnck,bnc,nc->bnk', basis, value, batch.weight)
    global_part = torch.einsum('bnck,bnk->bnc', basis, coefficient)
    gain = _gain(gain_head(latent[:, ids]), gain_limit)
    corrected = value + (gain - 1) * global_part
    return local.index_copy(1, ids, corrected.to(local.dtype))


def _split_particle_projection(state, local, latent, gain_head, gain_limit, plan):
    basis, weighted_basis = plan.particle_projection
    values = local[:, plan.ids]
    translation = values[..., :3].double()
    rotation = None
    if plan.frame_index is not None:
        rotation = _frame(state.x.index_select(1, plan.frame_index).detach()).double() @ plan.reference_frame.T
    # The particle mass metric is isotropic. Rotate the input and output
    # vectors around the reference projection instead of rotating each mode.
    reference = translation if rotation is None else translation @ rotation
    coefficients = reference.flatten(1) @ weighted_basis
    global_part = (coefficients @ basis.T).reshape_as(translation)
    if rotation is not None:
        global_part = global_part @ rotation.transpose(-1, -2)
    gain = _gain(gain_head(latent[:, plan.ids].mean(1)), gain_limit)
    corrected = translation + (gain[:, :, None] - 1) * global_part
    return torch.cat((corrected.to(local.dtype), values[..., 3:]), dim=-1)


def split_response(scene, state, local, latent, gain_head,*,gain_limit=2.,plans=None):
    tensors=(scene.rest_x,scene.rest_q,scene.mass,scene.inertia,scene.dof,scene.movable,scene.object_id,scene.body)
    particle_projection = getattr(scene, 'metadata', {}).get('contract_particle_geometric_readout', False)
    version = (id(scene), int(getattr(scene, 'static_geometry_generation', 0)),
               scene.length, particle_projection, tuple((id(value),value._version) for value in tensors))
    if plans is None and getattr(scene, '_direct_geometric_version', None) != version:
        scene._direct_geometric_plans = prepare(scene)
        scene._direct_geometric_version = version
        if hasattr(scene, '_direct_rigid_geometric_batch'):
            del scene._direct_rigid_geometric_batch
    if (plans is None and not torch.is_grad_enabled()
            and getattr(scene, 'metadata', {}).get('packed_rigid_geometric_readout', False)):
        if not hasattr(scene, '_direct_rigid_geometric_batch'):
            scene._direct_rigid_geometric_batch = RigidGeometricBatch.from_plans(scene._direct_geometric_plans)
        batch = scene._direct_rigid_geometric_batch
        if batch is not None:
            return _split_rigid_batch(scene, state, local, latent, gain_head, gain_limit, batch)
    result = local
    for plan in (scene._direct_geometric_plans if plans is None else plans):
        if particle_projection and plan.particle_projection is not None and not torch.is_grad_enabled():
            corrected = _split_particle_projection(state, local, latent, gain_head, gain_limit, plan)
            result = result.index_copy(1, plan.ids, corrected)
            continue
        with torch.no_grad():
            frame = None
            if plan.body_root is not None:
                frame = so3.matrix(state.q[:, plan.body_root].detach()).double()
            elif plan.frame_index is not None:
                frame = _frame(state.x.index_select(1, plan.frame_index).detach()).double()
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
        gain = _gain(gain_head(pooled), gain_limit)
        # delta = Q*a + (u-Pu), a learned from the same shared latent and
        # its local learned field. No H metric or inverse fixes amplitude.
        corrected = value + (gain[:, :, None]-1) * global_part
        result = result.index_copy(1, plan.ids, corrected.to(local.dtype))
    return result
