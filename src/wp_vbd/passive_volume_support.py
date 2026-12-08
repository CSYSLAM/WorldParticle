"""Learn a short volume response on a passive load-bearing contact patch."""

import torch
from torch import nn

from .actuated_response import actuated_nodes
from .data import State
from .inertial_motion_readout import limit_vector


def support_chart(scene, state, contacts, depth=None, points=None):
    """Find a causal upward patch on a free body with clear actuated contacts."""
    soft = contacts.soft
    if not len(soft.corners):
        return None
    if depth is None or points is None:
        points, _, depth = soft.geometry(state, scene.body_com, jacobian=False)
    owners = soft.ports.owners[:, 0]
    driven = actuated_nodes(scene)[owners]
    enabled = contacts.soft_material.stiffness > 0.
    if bool(((depth[0] > -.0015) & driven & enabled).any()):
        return None
    gravity = scene.gravity.reshape(-1, 3)[0]
    up = -gravity / gravity.norm().clamp_min(1e-12)
    eligible = (enabled & scene.movable[owners] & ~driven & ((soft.normal @ up) > .98)
                & (depth[0] >= soft.shape_margin - .001))
    if int(eligible.sum()) < 3:
        return None
    row = torch.where(eligible, depth[0] - soft.shape_margin, -torch.inf).argmax()
    owner = owners[row]
    normal = soft.normal[row]
    points = points[0, :, 0]
    anchor = points[row]
    delta = points - anchor
    patch = eligible & (owners == owner) & ((soft.normal @ normal) > .999) & ((delta @ normal).abs() < .0005)
    tangent = delta - (delta @ normal)[:, None] * normal
    extent = tangent[patch]
    if len(extent) < 3:
        return None
    span = extent[extent.norm(dim=-1).argmax()].expand_as(extent)
    if not bool((torch.linalg.cross(span, extent).norm(dim=-1) > 1e-5).any()):
        return None
    velocity = state.v[0, owner] + torch.linalg.cross(state.omega[0, owner], anchor - state.x[0, owner])
    return anchor, normal, velocity, owner


def supported_endpoint(scene, state, contacts, chart):
    """Check that a learned relaxation retains a loaded patch and small rates."""
    soft = contacts.soft
    owner = soft.ports.owners[:, 0]
    passive = owner == chart[3]
    count = len(scene.material_momentum_geometry['weights'])
    vertices = state.v[:, :count]
    absolute = vertices.norm(dim=-1) <= .025
    relative = (vertices - chart[2]).norm(dim=-1) <= .025
    if not bool((absolute & relative).all()):
        return False
    depth = soft.geometry(state, scene.body_com, jacobian=False)[-1]
    floor = passive & ((soft.normal @ chart[1]) > .98) & (contacts.soft_material.stiffness > 0.)
    return bool((((depth > soft.shape_margin + 1e-5) & floor).sum(-1) >= 3).all())


class PassiveVolumeSupport(nn.Module):
    """Bounded impulse and deformation readouts around an incoming support plane."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(17, 40), nn.SiLU(), nn.Linear(40, 32), nn.SiLU())
        self.bulk = nn.Linear(32, 6)
        self.local = nn.Linear(32, 6)
        for head in (self.bulk, self.local):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x, velocity, weight, radius, gravity, material, plane, normal, surface_rate, dt):
        center = (x * weight[..., None]).sum(1)
        mean_rate = (velocity * weight[..., None]).sum(1)
        gap = ((x - plane[:, None]) * normal[:, None]).sum(-1) - radius
        pooled_inputs = torch.cat(((mean_rate - surface_rate) * 10., normal, material,
                                  x.new_full((len(x), 1), 120 * dt)), -1)
        features = torch.cat(((x - center[:, None]) * 34., (velocity - mean_rate[:, None]) * 10.,
                             gap[..., None] * 200., pooled_inputs[:, None].expand(-1, x.shape[1], -1)), -1)
        latent = self.embed(features.clamp(-8., 8.))
        bulk = self.bulk((latent * weight[..., None]).sum(1)).tanh().unflatten(-1, (2, 3))
        local = .045 * self.local(latent).tanh().unflatten(-1, (2, 3))
        local = local - (local * weight[..., None, None]).sum(1, keepdim=True)
        axis = normal[:, None]
        load = (bulk * axis).sum(-1, keepdim=True).clamp_min(0.) * .18
        tangent = bulk - (bulk * axis).sum(-1, keepdim=True) * axis
        friction = material[..., -1].expm1()[:, None, None]
        impulse = load * axis + limit_vector(tangent * .18, load * friction)
        transport, rate = (velocity[:, :, None] + dt * gravity[:, None, None] +
                           (120 * dt) * (impulse[:, None] + local)).unbind(2)
        next_x = x + dt * transport
        next_plane = plane + dt * surface_rate
        next_gap = ((next_x - next_plane[:, None]) * normal[:, None]).sum(-1) - radius
        lift = (-.0002 - next_gap.amin(-1)).clamp(0., .002)
        relative = mean_rate - surface_rate
        settled = ((gap.amin(-1) <= .0003) & (relative.norm(dim=-1) <= .035)
                   & ((relative * normal).sum(-1) <= .006))
        # Keep a loaded patch within a shallow geometric contact band during
        # low-speed relaxation. Separating or impacting material keeps its impulse.
        rise = (next_gap.amin(-1) + lift + .00006).clamp(0., .00065) * settled
        lift = lift - rise
        next_x = next_x + lift[:, None, None] * normal[:, None]
        closing = ((rate - surface_rate[:, None]) * normal[:, None]).sum(-1).clamp_max(0.)
        loaded = next_gap + lift[:, None] <= .00025
        rate = rate - (closing * loaded)[..., None] * normal[:, None]
        relative_nodes = rate - surface_rate[:, None]
        limited = surface_rate[:, None] + limit_vector(relative_nodes, .018)
        rate = torch.where(settled[:, None, None], limited, rate)
        return next_x, rate


def apply(head, geometry, chart, start, endpoint, predicted_rate, dt):
    n = len(geometry['weights'])
    fields = ('weights', 'radius', 'gravity', 'condition')
    x, v = head(start.x[:, :n].float(), start.v[:, :n].float(),
                *(geometry[key][None] for key in fields), *(field.float()[None] for field in chart[:3]), dt)
    updated_x = torch.cat((x.to(endpoint.x), endpoint.x[:, n:]), 1)
    updated_rate = torch.cat((v.to(predicted_rate), predicted_rate[:, n:, :3]), 1)
    return (State(updated_x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history),
            torch.cat((updated_rate, predicted_rate[..., 3:]), -1))
