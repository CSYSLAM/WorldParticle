"""Grasp-frame readout for the bulk motion of one unpinned volumetric object."""

import torch
from torch import nn
from torch.nn import functional as F

from . import math3d as so3
from .data import State

DT = 1. / 120.


def setup(values, *, box_type, collision_flag):
    """Use the authored boxes of a two-jaw mimic and its horizontal support."""
    joint, mimic = values['joint__owners'], values['mimic__pairs']
    if tuple(mimic.shape) != (1, 2):
        raise ValueError('The pilot requires one pair of coupled jaws')
    jaws = joint[mimic[0], 1]
    n = len(values['source__particle_radius'])
    if not bool(values['movable'][:n].all()) or bool((jaws < n).any()):
        raise ValueError('The pilot requires one movable material and two rigid jaws')
    owner = values['source__shape_body']
    scales = values['source__shape_scale']
    pose = values['source__shape_transform']
    collidable = (values['source__shape_flags'] & collision_flag) != 0
    is_box = values['source__shape_type'] == box_type
    selectors = [(owner + n == jaw) & collidable for jaw in jaws]
    if any(not bool(m.any()) or bool((m & ~is_box).any()) for m in selectors):
        raise ValueError('Jaw collision geometry must consist of oriented boxes')
    if int(selectors[0].sum()) != int(selectors[1].sum()):
        raise ValueError('Jaws must have equal box counts')
    ids = torch.stack([torch.where(mask)[0] for mask in selectors])
    table = collidable & is_box & (owner < 0) & (pose[:, 3:6].abs().amax(-1) < 1e-7)
    if int(table.sum()) != 1:
        raise ValueError('The pilot requires one horizontal box support')
    table_id = torch.where(table)[0][0]
    mass = values['mass'][:n].float()
    return {
        'jaws': jaws, 'mass': mass, 'weights': mass / mass.sum(),
        'radius': values['source__particle_radius'].float(),
        'pad_offset': (pose[ids, :3] - values['body_com'][jaws, None]).float(),
        'pad_rotation': pose[ids, 3:].float(), 'pad_extent': scales[ids].float(),
        'pad_margin': values['source__shape_margin'][ids].float(),
        'table_position': pose[table_id, :3].float(), 'table_extent': scales[table_id].float(),
        'gravity': values['gravity'].reshape(-1, 3)[0].float(),
        'condition': values['condition'].float(),
    }


def mean(value, geometry):
    return (value * geometry['weights'][..., None]).sum(-2)


def local_frame(jaw_position):
    up = jaw_position.new_tensor([0., 0., 1.]).expand_as(jaw_position[:, 0])
    axis = jaw_position[:, 1] - jaw_position[:, 0]
    axis = axis - (axis * up).sum(-1, keepdim=True) * up
    lateral = F.normalize(axis, dim=-1)
    other = torch.linalg.cross(up, lateral)
    return torch.stack((lateral, other, up), -1)


def surface_gaps(material, jaw_x, jaw_q, geometry):
    centers = jaw_x[:, :, None] + so3.rotate(jaw_q[:, :, None], geometry['pad_offset'])
    rotation = so3.multiply(jaw_q[:, :, None], geometry['pad_rotation'])
    position = material[:, None, None] - centers[..., None, :]
    offset = so3.rotate(so3.conjugate(rotation)[..., None, :], position).abs()
    offset = offset - geometry['pad_extent'][..., None, :]
    distance = offset.clamp_min(0.).norm(dim=-1) + offset.amax(dim=-1).clamp_max(0.)
    gap = distance - geometry['radius'][..., None, None, :] - geometry['pad_margin'][..., None]
    nearest = gap.amin(dim=2)
    table_x = geometry['table_position']
    extent = geometry['table_extent']
    inside = ((material[..., :2] - table_x[..., None, :2]).abs() <= extent[..., None, :2]).all(-1)
    bottom = material[..., 2] - geometry['radius']
    floor = (bottom - (table_x[..., 2:] + extent[..., 2:])).masked_fill(~inside, 1.)
    return nearest, floor


class MaterialMomentumReadout(nn.Module):
    """Read out mass-weighted transport and terminal momentum at 120 Hz."""
    def __init__(self):
        super().__init__()
        self.response = nn.Sequential(nn.Linear(22, 80), nn.SiLU(), nn.Linear(80, 80),
                                      nn.SiLU(), nn.Linear(80, 6))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self, center, velocity, material, jaw_x, jaw_q, jaw_v, geometry, dt, *, bilateral=False,
                contact=None):
        if contact is None:
            contact = local_frame(jaw_x), *surface_gaps(material, jaw_x, jaw_q, geometry)
        frame, nearest, floor = contact
        gap, gap_floor = nearest.amin(-1), floor.amin(-1)
        density = (1. - nearest / .004).clamp(0., 1.).mean(-1)

        def local(vector):
            return torch.einsum('bi,bij->bj', vector, frame)

        middle = jaw_x.mean(-2)
        carrier = jaw_v.mean(-2)
        jaw_axis = jaw_x[:, 1] - jaw_x[:, 0]
        aperture = jaw_axis.norm(dim=-1, keepdim=True)
        change = ((jaw_v[:, 1] - jaw_v[:, 0]) * F.normalize(jaw_axis, dim=-1)).sum(-1, keepdim=True)
        # All material values and contact features are known at the incoming state.
        features = torch.cat((local(center - middle) * 35., local(velocity - carrier) * 8.,
                              local(carrier) * 8., local(velocity) * 8.,
                              aperture * 20., change * 8., gap * 125., density * 4.,
                              gap_floor[:, None] * 40., geometry['condition'].expand(len(center), -1)), dim=-1)
        axes = self.response(features.to(self.response[0].weight).clamp(-6., 6.)).to(center)
        contact = (1. - gap.min(dim=-1).values / .004).clamp(0., 1.)
        free = velocity + dt * geometry['gravity']
        shape_residual = torch.einsum('bij,bj->bi', frame, axes[:, :3].tanh() * .35)
        rate_residual = torch.einsum('bij,bj->bi', frame, axes[:, 3:].tanh() * .35)
        authority = contact[:, None]
        if bilateral:
            opening = .5 * dt * change[:, 0].clamp_min(0.)
            opposing = (1. - (gap.amax(-1) + opening) / .0015).clamp(0., 1.)
            vertical = torch.where(gap_floor > .001, contact * opposing, contact)
            authority = torch.stack((contact, contact, vertical), -1)
        transport = free + authority * shape_residual
        rate = free + authority * rate_residual
        # Static support is unilateral. It may remove closing motion and
        # dissipate horizontal momentum, but cannot pull toward the surface.
        floor = (-.00025 - gap_floor) / dt
        height_rate = torch.maximum(transport[:, 2], floor)
        stopped = (gap_floor + dt * transport[:, 2]) < -.00025
        normal_change = (height_rate - transport[:, 2]).clamp_min(0.)
        friction = geometry['condition'][..., -1].expm1()
        capacity = friction * normal_change
        def shrink(value):
            return value * (1. - capacity / value.norm(dim=-1).clamp_min(1e-12)).clamp(0., 1.)[:, None]
        transport = torch.cat((shrink(transport[:, :2]), height_rate[:, None]), -1)
        rate = torch.cat((shrink(rate[:, :2]), torch.where(stopped, rate[:, 2].clamp_min(0.), rate[:, 2])[:, None]), -1)
        return center + dt * transport, rate


def bound_shape(scene, before, candidate):
    """Keep the common translation and limit only the relative deformation."""
    tets = scene.tets
    old = before[:, tets]
    new = candidate[:, tets]
    old_edge = (old[:, :, 1:] - old[:, :, :1]).transpose(-1, -2)
    new_edge = (new[:, :, 1:] - new[:, :, :1]).transpose(-1, -2)
    base = old_edge @ scene.tet_Dm
    direction = (new_edge - old_edge) @ scene.tet_Dm
    # Favor the full learned shape when it lies inside the volume range.
    # These are parallel geometric checks, with no extra response solve.
    scale = before.new_tensor([1., .5, .25, .125, 0.])
    candidates = base[:, None] + scale[None, :, None, None, None] * direction[:, None]
    volume = torch.linalg.det(candidates)
    old_volume = volume[:, -1:]
    lower = old_volume.clamp_max(.58) - 1e-6
    upper = old_volume.clamp_min(1.6) + 1e-6
    valid = ((volume >= lower) & (volume <= upper)).all(-1)
    return (scale * valid).amax(dim=1)


def attach(head, geometry, scene, start, endpoint, predicted_rate, dt):
    """Replace the bulk endpoint while retaining the shared material deformation."""
    n = len(geometry['weights'])
    position = start.x[:, :n]
    center = mean(position, geometry)
    velocity = mean(start.v[:, :n], geometry)
    jaws = geometry['jaws']
    previous = position - center[:, None]
    incoming = start.v[:, :n] - velocity[:, None]
    strain = getattr(scene, 'material_strain_readout', None)
    jaw_x, jaw_q, jaw_v = (value[:, jaws].float() for value in (start.x, start.q, start.v))
    position_f32, center_f32 = position.float(), center.float()
    contact = local_frame(jaw_x), *surface_gaps(position_f32, jaw_x, jaw_q, geometry)
    target, rate = head(center_f32, velocity.float(), position_f32, jaw_x, jaw_q, jaw_v, geometry, dt,
                        bilateral=scene.metadata.get('material_momentum_bilateral_support', False),
                        contact=contact)
    if strain is None:
        shape = endpoint.x[:, :n] - mean(endpoint.x[:, :n], geometry)[:, None]
        learned_rate = predicted_rate[:, :n, :3]
        relative = learned_rate - mean(learned_rate, geometry)[:, None]
    else:
        shape, relative = strain(previous.float(), incoming.float(), center_f32, jaw_x, jaw_q, jaw_v,
                                 geometry, scene.material_strain_topology, contact=contact)
        shape, relative = shape.to(previous), relative.to(incoming)
    blend = bound_shape(scene, previous, shape)[:, None, None]
    x = torch.cat((target[:, None] + previous + blend * (shape - previous), endpoint.x[:, n:]), 1)
    v = torch.cat((rate[:, None] + incoming + blend * (relative - incoming), predicted_rate[:, n:, :3]), 1)
    result = State(x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history)
    return result, torch.cat((v, predicted_rate[..., 3:]), -1), blend.amin()
