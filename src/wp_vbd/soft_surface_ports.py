"""Owned native soft-feature geometry mapped to prototype point ports.

This is a geometry snapshot, not force eligibility, CCD or solver admission.
Rigid primitive metadata is retained even when its contact weight is zero.
"""
from dataclasses import dataclass

import torch

from . import math3d as so3
from .contact_ports import PointPorts
from .data import State
from .native_array import native_tensor


class SoftContactCapacityError(ValueError):
    def __init__(self, required, capacity):
        self.required = required
        self.capacity = capacity
        super().__init__(f'Native soft feature capacity overflow: {required} records for {capacity} slots')


def native_state(model, native, wp):
    n, b = model.particle_count, model.body_count
    if n < 1:
        raise ValueError('A soft-port state requires actual material particles')
    particle = wp.to_torch(native.particle_q).double()
    pose = wp.to_torch(native.body_q).double() if b else None
    device = particle.device
    x = torch.zeros(1, n+b+1, 3, device=device, dtype=torch.float64)
    q = torch.zeros(1, n+b+1, 4, device=device, dtype=torch.float64); q[..., 3] = 1.
    com = torch.zeros(n+b+1, 3, device=device, dtype=torch.float64)
    if n: x[0, :n] = particle
    if b:
        if bool((pose[:, 3:].norm(dim=-1) < 1e-12).any()):
            raise ValueError('Degenerate native body orientation')
        com[n:n+b] = wp.to_torch(model.body_com).double()
        q[0, n:n+b] = so3.normalize(pose[:, 3:])
        x[0, n:n+b] = pose[:, :3]+so3.rotate(q[0, n:n+b], com[n:n+b])
    body = torch.arange(n+b+1, device=device) >= n
    return State(x, q, torch.zeros_like(x), torch.zeros_like(x)), com, body


@dataclass
class SoftSurfacePorts:
    ports: PointPorts
    source_slots: torch.Tensor
    shape: torch.Tensor
    corners: torch.Tensor
    feature_size: torch.Tensor
    rigid_primitive: torch.Tensor
    normal: torch.Tensor
    radius: torch.Tensor
    shape_margin: torch.Tensor
    body_local_velocity: torch.Tensor
    mesh_force_filter: object = None

    @classmethod
    def snapshot(cls, model, contacts, wp, *, header=None):
        count = int(wp.to_torch(contacts.soft_contact_count)[0]) if header is None else header.soft_count
        capacity = len(contacts.soft_contact_particle)
        if count < 0:
            raise ValueError(f'Negative native soft feature count: {count}')
        if count > capacity:
            raise SoftContactCapacityError(count, capacity)
        if count and not model.particle_count:
            raise ValueError('Soft feature owner is outside the particle scene')
        if count and not model.shape_count:
            raise ValueError('Invalid native soft feature shape')

        def take(name, dtype=None):
            value = native_tensor(wp, getattr(contacts, name))[:count]
            return value.clone() if dtype is None else value.to(dtype=dtype, copy=True)

        corners = take('soft_contact_indices', torch.long)
        bary = take('soft_contact_barycentric')
        shape = take('soft_contact_shape', torch.long)
        particle_view = take('soft_contact_particle', torch.long)
        valid = corners >= 0
        feature_size = valid.sum(-1)
        expected = torch.where(feature_size == 1, corners[:, 0], -torch.ones_like(particle_view))
        # Clamp only gathers that run before the shared validation read.
        # The original IDs still determine what data can be published.
        safe_shape = shape.clamp(0, model.shape_count - 1)
        safe_corners = corners.clamp(0, model.particle_count - 1)
        body = native_tensor(wp, model.shape_body)[safe_shape].long()
        normal = take('soft_contact_normal', torch.float64)
        # Native edge/face force uses the largest radius of all corners,
        # including corners whose barycentric contact weight is zero.
        radii = native_tensor(wp, model.particle_radius)[safe_corners].double()
        radius = torch.where(valid, radii, 0.).amax(-1)
        margin = native_tensor(wp, model.shape_margin)[safe_shape].double()
        velocity = take('soft_contact_body_vel', torch.float64)
        bad_corner, bad_padding, bad_view, bad_shape, bad_body, bad_normal, bad_geometry = torch.stack((
            ((corners < -1) | (corners >= model.particle_count)).any(),
            (~valid[:, 0] | (~valid[:, 1] & valid[:, 2])).any(),
            (particle_view != expected).any(),
            ((shape < 0) | (shape >= model.shape_count)).any(),
            ((body < -1) | (body >= model.body_count)).any(),
            ~torch.isfinite(normal).all() | ((normal.square().sum(-1)-1).abs() > 1e-5).any(),
            ~(torch.isfinite(radius).all() & torch.isfinite(margin).all() & torch.isfinite(velocity).all())
            | (radius < 0).any() | (margin < 0).any(),
        )).tolist()
        if bad_corner:
            raise ValueError('Soft feature owner is outside the particle scene')
        if bad_padding:
            raise ValueError('Soft feature corners must use trailing -1 padding')
        if bad_view:
            raise ValueError('Particle-only view disagrees with full feature metadata')
        if bad_shape:
            raise ValueError('Invalid native soft feature shape')
        if bad_body:
            raise ValueError('Invalid rigid soft-feature owner')
        n, b = model.particle_count, model.body_count
        body = torch.where(body < 0, n+b, n+body)
        owners = torch.cat((body[:, None], corners), -1)
        weights = bary.new_zeros(count, 2, 4)
        weights[:, 0, 0] = 1.; weights[:, 1, 1:] = bary
        rigid = torch.zeros(count, 2, device=bary.device, dtype=torch.bool); rigid[:, 0] = True
        local = bary.new_zeros(count, 2, 3); local[:, 0] = take('soft_contact_body_pos')
        mask = torch.arange(n+b+1, device=bary.device) >= n
        ports = PointPorts(owners, weights, rigid, local, mask, surface_layout=True)
        if bad_normal:
            raise ValueError('Invalid native soft-feature normal')
        normal = normal/normal.norm(dim=-1, keepdim=True)
        if bad_geometry:
            raise ValueError('Invalid soft-feature radius, margin or velocity')
        mesh_filter = None
        if getattr(contacts, '_soft_contact_mesh_data', None) is not None:
            from .surface_mesh_filter import MeshForceFilter
            mesh_filter = MeshForceFilter(model, contacts, count, source_checked=header is not None)
        return cls(ports, torch.arange(count, device=bary.device), shape, corners, feature_size,
                   take('soft_contact_rigid_indices', torch.long), normal, radius, margin, velocity, mesh_filter)

    def geometry(self, state, body_com, *, jacobian=True):
        from .inference_kinematics import memoize

        ports = self.ports
        sources = (state.x, state.q, body_com, ports.ids, ports.weights, ports.local_points,
                   ports.rigid, ports.body_mask, self.normal, self.radius, self.shape_margin)
        return memoize('soft_surface_geometry', self, sources, (jacobian,),
                       lambda: self._geometry_uncached(state, body_com, jacobian=jacobian))

    def _geometry_uncached(self, state, body_com, *, jacobian):
        point, jacobian = self.ports.geometry(state, body_com,jacobian=jacobian)
        distance = ((point[:, :, 1]-point[:, :, 0])*self.normal).sum(-1)
        depth = self.radius+self.shape_margin-distance
        return point, jacobian, depth
