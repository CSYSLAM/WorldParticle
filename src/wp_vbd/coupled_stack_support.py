"""A learned two-contact update for a volume resting on a grounded rigid body."""

from typing import NamedTuple

import torch
from torch import nn

from . import math3d as so3
from .data import State
from .passive_volume_support import support_chart, supported_endpoint


class StackChart(NamedTuple):
    top: tuple
    ground: torch.Tensor
    normal: torch.Tensor
    foot: torch.Tensor
    cap: torch.Tensor
    cap_normal: torch.Tensor


def stack_chart(scene, state, contacts, top):
    """Require a broad stationary patch below the same passive load carrier."""
    rigid = contacts.rigid
    owner = top[3]
    pairs = rigid.owners
    slots = (pairs[:, 1] == owner).long()
    rows = torch.arange(len(pairs), device=pairs.device)
    stationary = pairs[rows, 1 - slots]
    up = top[1]
    normals = rigid.normal * (2 * slots[:, None] - 1)
    skeleton, _, depth = rigid.geometry(scene, state)[-3:]
    overlap = depth[0] - rigid.physical_margin
    incident = (pairs == owner).any(-1)
    if bool((incident & scene.movable[stationary] & (overlap > -.001)).any()):
        return None
    eligible = (incident & ~scene.movable[stationary] & (rigid.material > 0.)
                & ((normals @ up) > .98) & (overlap >= -.0003)
                & (rigid.surface_velocity.norm(dim=-1) < 1e-6)
                & (state.v[0, stationary].norm(dim=-1) < 1e-6)
                & (state.omega[0, stationary].norm(dim=-1) < 1e-6))
    if int(eligible.sum()) < 3:
        return None
    foot = skeleton[0, rows, slots]
    row = overlap.masked_fill(~eligible, -torch.inf).argmax()
    normal = normals[row]
    ground = foot[row] + overlap[row] * normal
    bottom = foot[eligible] - foot[row]
    span = bottom[bottom.norm(dim=-1).argmax()].expand_as(bottom)
    if not bool((torch.linalg.cross(span, bottom) @ normal).abs().gt(1e-5).any()):
        return None
    # Retain the contact witnesses in the cube's frame. Both faces move
    # with the same predicted rigid pose, including its angular rate.
    inverse = so3.conjugate(state.q[0, owner])
    center = state.x[0, owner]
    return StackChart(top, ground, normal, so3.rotate(inverse, foot[row] - center),
                      so3.rotate(inverse, top[0] - center), so3.rotate(inverse, top[1]))


def causal_stack_chart(scene, state, contacts):
    """Admit a passive stack only in the trained low-speed contact regime."""
    from .inertial_fallback import volume_ratio

    weights = scene.material_momentum_geometry['weights']
    velocity = state.v[:, :len(weights)]
    speed = velocity.norm(dim=-1).amax(-1)
    center_speed = (velocity * weights[None, :, None]).sum(1).norm(dim=-1)
    if not bool(((speed <= .12) & (center_speed <= .035)).all()):
        return None
    top = support_chart(scene, state, contacts)
    if top is None:
        return None
    owner = top[3]
    quiet = ((state.v[:, owner].norm(dim=-1) <= .02) &
             (state.omega[:, owner].norm(dim=-1) <= .15))
    if not bool(quiet.all()):
        return None
    ratios = volume_ratio(scene, state)
    local_tolerance = scene.metadata.get('stack_local_volume_tolerance', False)
    if local_tolerance:
        admissible = (ratios >= .5 - 1e-6).all(-1) & ((ratios < .65).sum(-1) <= len(scene.tets) // 10)
    else:
        admissible = (ratios >= .65).all(-1)
    if not bool(admissible.all()):
        return None
    return stack_chart(scene, state, contacts, top)


class CoupledStackSupport(nn.Module):
    """Predict internal and ground impulses and bounded relaxation rates."""

    schema = 'coupled_stack_support_v2'

    def __init__(self, *, shape_relaxation=False):
        super().__init__()
        self.response = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 6))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)
        self.shape_recovery = None
        if shape_relaxation:
            self.shape_recovery = nn.Sequential(nn.Linear(13, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(self.shape_recovery[-1].weight)
            nn.init.constant_(self.shape_recovery[-1].bias, -2.)

    def forward(self, x, v, body, q, body_v, omega, weight, radius, gravity, material,
                soft_fraction, ground, normal, foot, cap, cap_normal, dt, *, rest=None):
        soft_v = (v * weight[..., None]).sum(-2)
        soft_gap = self.gap(x, radius, body + so3.rotate(q, cap), so3.rotate(q, cap_normal))
        ground_gap = ((body + so3.rotate(q, foot) - ground) * normal).sum(-1)
        relative = soft_v - body_v
        features = torch.cat((1000 * ground_gap[:, None], 1000 * soft_gap[:, None], 20 * body_v,
                              20 * relative, soft_fraction[:, None], material), -1)
        quality = self.response(features.clamp(-6., 6.))
        # Rebalance gravity exactly at rest. Learned normal corrections must
        # dissipate incoming motion and vanish when the contact is stationary.
        normal_decay = 1. - (1. - .5 * quality[:, :2].sigmoid()).pow(120 * dt)
        upper, lower = normal_decay.split(1, dim=-1)
        slip, ground_slip, spin, strain = (1. - (1. - .85 * quality[:, 2:].sigmoid()).pow(120 * dt)).unbind(-1)
        upward = -gravity * dt
        soft_mass = soft_fraction[:, None]
        rigid_mass = 1. - soft_mass
        inner = soft_mass * upward - soft_mass * rigid_mass * upper * (relative * normal).sum(-1, keepdim=True) * normal
        outer = upward - rigid_mass * lower * (body_v * normal).sum(-1, keepdim=True) * normal
        soft_next = soft_v + dt * gravity + inner / soft_mass
        rigid_next = body_v + dt * gravity + (outer - inner) / rigid_mass
        # Exchange a common friction impulse with opposite signs. The ground
        # channel is the only source of change in whole-stack momentum.
        slip_rate = self.tangent(soft_next - rigid_next, normal)
        exchange = slip[:, None] * slip_rate * soft_mass * rigid_mass
        soft_next = soft_next - exchange / soft_mass
        rigid_next = rigid_next + exchange / rigid_mass
        rigid_next = rigid_next - ground_slip[:, None] * self.tangent(rigid_next, normal)
        # In the supported low-speed regime, a sole constant-gap requirement
        # closes the normal carrier. Local deformation keeps its own rates.
        rigid_next = self.normal_limit(rigid_next, normal)
        soft_next = rigid_next + self.normal_limit(soft_next - rigid_next, normal)
        spin_next = omega * (1. - spin[:, None])
        rotation = so3.multiply(so3.exp(dt * spin_next), q)
        carried = body + dt * rigid_next
        foot_next = carried + so3.rotate(rotation, foot)
        clearance = ((foot_next - ground) * normal).sum(-1)
        carried = carried + self.contact_offset(clearance)[:, None] * normal
        local_rate = (v - soft_v[:, None]) * (1. - strain[:, None, None])
        if self.shape_recovery is not None:
            from .material_strain_readout import fit_rigid
            from .inertial_motion_readout import limit_vector
            if rest is None:
                raise ValueError('Learned shape relaxation requires the physical rest mesh')
            shape = x - (x * weight[..., None]).sum(1, keepdim=True)
            strain_target = fit_rigid(shape, rest, weight) - shape
            magnitude = (strain_target.square().sum(-1) * weight).sum(-1).clamp_min(1e-20).sqrt()
            feature = torch.cat((features, magnitude[:, None] / .003), -1).clamp(-6., 6.)
            recovery = 12. * self.shape_recovery(feature).sigmoid()
            local = limit_vector(strain_target * recovery[:, None], .012)
            local_rate = local_rate + local - (local * weight[..., None]).sum(1, keepdim=True)
        speed = soft_next[:, None] + local_rate
        points = x + dt * speed
        cap_up = so3.rotate(rotation, cap_normal)
        clearance = self.gap(points, radius, carried + so3.rotate(rotation, cap), cap_up)
        points = points + self.contact_offset(clearance)[:, None, None] * cap_up[:, None]
        return points, speed, carried, rotation, rigid_next, spin_next, torch.stack((inner, outer), 1)

    @staticmethod
    def tangent(value, normal):
        return value - (value * normal).sum(-1, keepdim=True) * normal

    @staticmethod
    def normal_limit(value, normal):
        speed = (value * normal).sum(-1, keepdim=True)
        return value + (speed.clamp(-.002, .002) - speed) * normal

    @staticmethod
    def gap(x, radius, anchor, normal):
        return (((x - anchor[:, None]) * normal[:, None]).sum(-1) - radius).amin(-1)

    @staticmethod
    def contact_offset(clearance):
        return (clearance.clamp(-.00015, -.00004) - clearance).clamp(-.0005, .0005)


def apply(head, geometry, chart, scene, start, endpoint, predicted_rate, dt, *, contacts=None):
    n = len(geometry['weights'])
    owner = chart.top[3].reshape(1)
    mass = scene.mass
    fraction = mass[:n].sum() / (mass[:n].sum() + mass[owner])
    fields = ('weights', 'radius', 'gravity', 'condition')
    x, v, center, q, body_v, spin, _ = head(
        start.x[:, :n].float(), start.v[:, :n].float(), start.x[:, owner[0]].float(),
        start.q[:, owner[0]].float(), start.v[:, owner[0]].float(), start.omega[:, owner[0]].float(),
        *(geometry[key][None] for key in fields), fraction.float(), *(x.float()[None] for x in chart[1:]), dt,
        rest=scene.material_strain_topology['rest'] if head.shape_recovery is not None else None)
    points = torch.cat((x.to(endpoint.x), endpoint.x[:, n:]), 1)
    points = points.index_copy(1, owner, center[:, None].to(points))
    rotation = endpoint.q.index_copy(1, owner, q[:, None].to(endpoint.q))
    linear = torch.cat((v.to(predicted_rate), predicted_rate[:, n:, :3]), 1)
    linear = linear.index_copy(1, owner, body_v[:, None].to(linear))
    angular = predicted_rate[..., 3:].index_copy(1, owner, spin[:, None].to(predicted_rate))
    result = State(points, rotation, endpoint.v, endpoint.omega, endpoint.history)
    if contacts is not None:
        shallow_limit = .00025
        if scene.metadata.get('seat_quiet_stack_on_witnesses', False):
            quiet = ((v.norm(dim=-1) <= .01).all() & (body_v.norm(dim=-1) <= .01).all()
                     & (spin.norm(dim=-1) <= .05).all())
            if bool(quiet):
                shallow_limit = .25 * geometry['radius'].amin()
        result = close_shallow_stack_gap(scene, result, contacts, chart, n, shallow_limit=shallow_limit)
    return result, torch.cat((linear, angular), -1)


def close_shallow_stack_gap(scene, state, contacts, chart, particle_count, *, shallow_limit=.00025):
    """Seat a quiet, broad support on its finite geometric witnesses."""
    soft = contacts.soft
    owner = soft.ports.owners[:, 0]
    particles = soft.ports.owners[:, 1:]
    same_volume = (particles < particle_count).all(-1)
    eligible = ((owner == chart.top[3]) & same_volume
                & ((soft.normal @ chart.top[1]) > .98)
                & (contacts.soft_material.stiffness > 0.))
    if not bool(eligible.any()):
        return state
    _, _, depth = soft.geometry(state, scene.body_com, jacobian=False)
    if soft.mesh_force_filter is not None:
        eligible = eligible & soft.mesh_force_filter(state, scene.body_com)
    overlap = (depth - soft.shape_margin).masked_fill(~eligible, -torch.inf)
    nearest = overlap.amax(-1)
    # The support head already handles the impulse. Correct only a small
    # geometric gap between its plane model and the finite contact patch.
    shallow = (nearest >= -shallow_limit) & (nearest <= 0.) & ((overlap >= -.001).sum(-1) >= 3)
    if not bool(shallow.any()):
        return state
    shift = torch.where(shallow, 2e-5 - nearest, 0.)[:, None, None] * chart.top[1]
    x = torch.cat((state.x[:, :particle_count] - shift, state.x[:, particle_count:]), 1)
    return State(x, state.q, state.v, state.omega, state.history)


def accepted(scene, state, contacts, chart):
    owner = chart.top[3]
    bottom = state.x[:, owner] + so3.rotate(state.q[:, owner], chart.foot)
    ground_gap = ((bottom - chart.ground) * chart.normal).sum(-1)
    return (bool((state.v[:, owner].norm(dim=-1) <= .02).all()) and
            bool((state.omega[:, owner].norm(dim=-1) <= .15).all()) and
            bool(((ground_gap >= -.0005) & (ground_gap <= .00005)).all()) and
            supported_endpoint(scene, state, contacts, chart.top))


def project_impact_rates(scene, state, contacts, carrier, accepted):
    """Resolve closing motion jointly at the volume and its passive support."""
    from .inertial_motion_readout import unilateral_impulse
    from .surface_joint_system import inverse_mass

    up = -scene.gravity.reshape(-1, 3)[0]
    up = up / up.norm().clamp_min(1e-12)
    soft = contacts.soft
    top = ((soft.ports.owners[:, 0] == carrier) & ((soft.normal @ up) > .75)
           & (contacts.soft_material.stiffness > 0.))
    if not bool(top.any()):
        return state

    rigid = contacts.rigid
    slot = (rigid.owners[:, 1] == carrier).long()
    index = torch.arange(len(slot), device=slot.device)
    ground = rigid.owners[index, 1 - slot]
    direction = rigid.normal * (2 * slot[:, None] - 1)
    floor = ((rigid.owners == carrier).any(-1) & ~scene.movable[ground] & ((direction @ up) > .95)
             & (rigid.material > 0.) & (rigid.surface_velocity == 0.).all(-1))
    depth = contacts.depth(scene, state)
    touching = depth >= contacts.physical_margin - .00003
    active = touching & torch.cat((floor, top)) & accepted[:, None]
    if not bool(active[:, len(floor):].any()):
        return state
    selected = torch.where(active.any(0))[0]
    owners = contacts.owners[selected].clamp_min(0)
    rows = contacts.normal_jacobian(scene, state)[:, selected] * active[:, selected, None, None]
    mobility = inverse_mass(scene, state)[:, owners]
    directions = (mobility @ rows[..., None])[..., 0]
    support = (directions * rows).sum((-1, -2)).clamp_min(1e-20).rsqrt()
    same_owner = owners[:, None, :, None] == owners[None, :, None, :]
    gram = torch.einsum('brik,bsjk,rsij->brs', rows, directions, same_owner.to(rows))
    gram = gram * support[:, :, None] * support[:, None, :]
    rates = torch.cat((state.v, state.omega), -1)
    closing = -(rows * rates[:, owners]).sum((-1, -2))
    correction = unilateral_impulse(
        gram, closing * support, fused=getattr(scene, 'compiled_response_kernels', False),
    ) * support
    change = torch.zeros_like(rates).index_add(1, owners.flatten(), (directions * correction[..., None, None]).flatten(1, 2))
    rates = rates + change
    return State(state.x, state.q, rates[..., :3], rates[..., 3:], state.history)
