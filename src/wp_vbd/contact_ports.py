"""Prototype sparse point ports for weighted face/edge contact.

This algebra is not yet connected to collision detection or a solver route.
It adds no independent virtual-particle DOF and makes no training admission.
"""
import torch

from . import math3d as so3
from .mixed_metric import MetricTerm
from .response_operator import skew


class PointPorts:
    """Two contact points mapped to at most four real physical owners.

    owners: [rows, slots], -1 for padding; weights: [rows, 2, slots].
    A rigid endpoint is one real body-local point. A material endpoint is
    a nonnegative affine combination of particle positions. Geometry and
    barycentric weights are frozen for one collision snapshot.
    """
    def __init__(self, owners, weights, rigid, local_points, body_mask):
        if owners.dtype != torch.long or owners.ndim != 2 or not 1 <= owners.shape[1] <= 4:
            raise ValueError('One to four integer physical owner slots required')
        rows, slots = owners.shape
        if weights.shape != (rows, 2, slots) or weights.dtype not in (torch.float32, torch.float64):
            raise ValueError('Two affine endpoint weight vectors required')
        if rigid.shape != (rows, 2) or rigid.dtype != torch.bool:
            raise ValueError('Explicit rigid endpoint types required')
        if local_points.shape != (rows, 2, 3) or not local_points.is_floating_point():
            raise ValueError('Body-local point coordinates required')
        if body_mask.ndim != 1 or body_mask.dtype != torch.bool or not len(body_mask):
            raise ValueError('Physical node ownership mask required')
        if any(value.device != owners.device for value in (weights, rigid, local_points, body_mask)):
            raise ValueError('Port arrays must share a device')
        if bool(((owners < -1) | (owners >= len(body_mask))).any()):
            raise ValueError('Contact owner is outside the physical scene')
        if not bool(torch.isfinite(weights).all() & torch.isfinite(local_points).all()):
            raise ValueError('Nonfinite contact port data')
        total = weights.double().sum(-1, keepdim=True)
        tolerance = max(1e-12, 8*torch.finfo(weights.dtype).eps)
        if bool((weights < 0).any()) or bool(((total-1).abs() > tolerance).any()):
            raise ValueError('Nonnegative endpoint weights must sum to one')
        if bool(((owners[:, None] < 0) & (weights != 0)).any()):
            raise ValueError('Padding cannot carry a contact weight')
        active = weights > 0
        if bool((active & (body_mask[owners.clamp_min(0)][:, None] != rigid[..., None])).any()):
            raise ValueError('A port cannot mix body and material ownership')
        if bool((rigid & (active.sum(-1) != 1)).any()):
            raise ValueError('A rigid point has exactly one physical body')
        self.owners = owners.detach().clone()
        self.ids = self.owners.clamp_min(0)
        # Native barycentric weights are FP32. Restore affine partition in
        # FP64 within their representation error, so common translation and
        # reciprocal forces do not inherit a sum-of-weights drift.
        self.weights = (weights.double()/total).detach().clone()
        self.rigid = rigid.detach().clone()
        self.local_points = local_points.detach().clone()
        self.body_mask = body_mask.detach().clone()
        self.node_count = len(body_mask)

    def geometry(self, state, body_com):
        batch = len(state.x); rows, slots = self.owners.shape
        if state.x.shape != (batch, self.node_count, 3) or state.q.shape != (batch, self.node_count, 4):
            raise ValueError('Physical state shape does not match ports')
        if body_com.shape != (self.node_count, 3):
            raise ValueError('COM offsets must use physical owner indexing')
        if not bool(torch.isfinite(state.x).all() & torch.isfinite(state.q).all() & torch.isfinite(body_com).all()):
            raise ValueError('Nonfinite physical port state')
        if bool((state.q[:, self.body_mask].norm(dim=-1) < 1e-12).any()):
            raise ValueError('Degenerate body orientation')
        weights = self.weights.to(state.x)
        q = so3.normalize(state.q[:, self.ids])[:, :, None].expand(-1, -1, 2, -1, -1)
        offset = self.local_points.to(state.x)[:, :, None] - body_com[self.ids][:, None]
        lever = so3.rotate(q, offset[None].expand(batch, -1, -1, -1, -1))
        lever = lever * self.rigid[None, :, :, None, None]
        point = ((state.x[:, self.ids][:, :, None] + lever) * weights[None, ..., None]).sum(-2)
        identity = torch.eye(3, device=state.x.device, dtype=state.x.dtype)
        translation = weights[None, ..., None, None] * identity
        translation = translation.expand(batch, rows, 2, slots, 3, 3)
        rotation = -skew(lever) * weights[None, ..., None, None]
        return point, torch.cat((translation, rotation), -1)

    def relative_jacobian(self, jacobian):
        relative = jacobian[:, :, 1] - jacobian[:, :, 0]
        # Coalesce repeated physical owners before diagonal compliance or
        # metric construction. Opposite endpoint weights can cancel exactly.
        same = (self.owners[:, :, None] == self.owners[:, None, :]) & (self.owners[:, :, None] >= 0)
        first = ~torch.tril(same, diagonal=-1).any(-1) & (self.owners >= 0)
        combined = torch.einsum('rst,brtci->brsci', same.to(relative.dtype), relative)
        return combined * first[None, :, :, None, None]

    def pullback(self, jacobian, covectors):
        pair = torch.einsum('brpsci,brpc->brsi', jacobian, covectors)
        result = pair.new_zeros(len(pair), self.node_count, 6)
        return result.index_add(1, self.ids.flatten(), pair.flatten(1, 2))

    def metric_term(self, jacobian, port_metric):
        if port_metric.shape != (*jacobian.shape[:2], 3, 3) or not bool(torch.isfinite(port_metric).all()):
            raise ValueError('A finite 3x3 relative-point metric is required')
        scale = port_metric.abs().amax((-1, -2)).clamp_min(1.)
        if bool(((port_metric-port_metric.transpose(-1, -2)).abs().amax((-1, -2)) > 1e-12*scale).any()):
            raise ValueError('Point metric must be symmetric')
        eigen, frame = so3.eigh_zero_safe((port_metric+port_metric.transpose(-1, -2))/2)
        if bool((eigen < -1e-12*scale[..., None]).any()):
            raise ValueError('Point metric must be positive semidefinite')
        relative = self.relative_jacobian(jacobian)
        rows = torch.einsum('brac,brsai->brcsi', frame, relative)
        return MetricTerm(self.ids, rows, eigen.clamp_min(0))

    def normal_compliance(self, jacobian, normal, inverse_blocks):
        row = torch.einsum('brc,brsci->brsi', normal, self.relative_jacobian(jacobian))
        return torch.einsum('brsi,brsij,brsj->br', row, inverse_blocks[:, self.ids], row)
