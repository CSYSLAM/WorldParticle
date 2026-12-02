"""Learn the tangential impulse left over after the shared rigid proposal."""
import torch
from torch import nn

from .data import State


class RigidSupportReadout(nn.Module):
    inputs = 9

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(self.inputs, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, 2.)

    def forward(self, features):
        return self.head(features).squeeze(-1).sigmoid()


def support_features(scene, start, state, contacts, packet, dt, *, learned_inputs=True):
    """Assemble broad fixed support, friction budget and causal slip features."""
    gravity = scene.gravity
    gravity_size = gravity.norm()
    up = -gravity / gravity_size.clamp_min(1e-20)
    moving = scene.movable[contacts.owners]
    mobile_slot = moving[:, 1].long()
    owners = contacts.owners.gather(1, mobile_slot[:, None]).squeeze(1)
    fixed = contacts.owners.gather(1, (1 - mobile_slot)[:, None]).squeeze(1)
    rows = torch.arange(len(owners), device=owners.device)
    point = packet['surface'][:, rows, mobile_slot]
    lever = point - state.x[:, owners]
    outward = contacts.normal * (2 * mobile_slot[:, None] - 1)
    point_rate = state.v[:, owners] + torch.linalg.cross(state.omega[:, owners], lever)
    normal_rate = (point_rate * outward).sum(-1)
    loaded = ((packet['start_depth'] > 0.) & packet['active'] &
              (packet['normal_load'] > 0.) & (normal_rate.abs() <= 4 * gravity_size * dt))
    stationary = ((state.v[:, fixed] == 0.).all(-1) & (state.omega[:, fixed] == 0.).all(-1)
                  & (contacts.surface_velocity == 0.).all(-1))
    support = loaded & stationary & (moving.sum(-1) == 1) & ((outward @ up) > .95)
    axis = torch.nn.functional.one_hot(up.abs().argmin(), 3).to(up)
    horizontal = torch.linalg.cross(up, axis)
    horizontal = horizontal / horizontal.norm().clamp_min(1e-20)
    first, second = lever @ horizontal, lever @ torch.linalg.cross(up, horizontal)
    impulse = packet['normal_load'] * contacts.mu * dt
    values = torch.stack((torch.ones_like(first), first, second, first.square(),
                          first * second, second.square(), impulse), -1)
    sums = state.x.new_zeros(len(state.x), scene.n, 7).index_add(1, owners, values * support[..., None])
    count, a, b, xx, xy, yy, maximum = sums.unbind(-1)
    divisor = count.clamp_min(1.)
    a, b = a / divisor, b / divisor
    xx, xy, yy = xx / divisor - a.square(), xy / divisor - a * b, yy / divisor - b.square()
    determinant = xx * yy - xy.square()
    extent = (xx + yy).clamp_min(0.)
    # Retain the geometric distinction between an area and a pivot.
    patch = (count >= 3) & (determinant > .002 * (xx + yy).square())
    budget = maximum / scene.mass.clamp_min(1e-20) * patch
    tangent = state.v - (state.v * up).sum(-1, keepdim=True) * up
    if not learned_inputs:
        return tangent, budget, None

    incoming = start.v - (start.v * up).sum(-1, keepdim=True) * up
    unit = (gravity_size * dt).clamp_min(1e-12)
    speed = tangent.norm(dim=-1)
    approach_delta = ((tangent - incoming) * tangent).sum(-1) / speed.clamp_min(1e-12)
    features = torch.stack((torch.log1p(count), torch.log1p(budget / unit),
        torch.log1p(speed / unit), torch.log1p(incoming.norm(dim=-1) / unit),
        (approach_delta / unit).clamp(-8., 8.),
        torch.log1p(state.omega.norm(dim=-1) * scene.body_radius / unit),
        (determinant / extent.square().clamp_min(1e-20)).clamp(0., .25),
        (extent.sqrt() / scene.body_radius.clamp_min(1e-12)).clamp(0., 2.),
        speed.new_full(speed.shape, 300 * dt)), -1).float()
    return tangent, budget, features


def apply(scene, start, state, contacts, packet, dt, head=None):
    if not len(contacts.owners):
        return state, 0
    tangent, budget, features = support_features(scene, start, state, contacts, packet, dt,
                                                learned_inputs=head is not None)
    if head is not None:
        budget = budget * head(features).to(budget)
    fraction = (budget / tangent.norm(dim=-1).clamp_min(1e-20)).clamp(0., 1.)
    result = State(state.x, state.q, state.v - fraction[..., None] * tangent, state.omega, state.history)
    return result, int((fraction > 0).sum())
