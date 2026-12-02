"""One Coulomb-bounded velocity correction on an established rigid support."""
import torch

from .data import State


def stabilize(scene, state, contacts, packet, dt):
    if not len(contacts.owners):
        return state, 0
    gravity = scene.gravity
    gravity_size = gravity.norm()
    up = -gravity / gravity_size.clamp_min(1e-20)
    moving = scene.movable[contacts.owners]
    mobile_slot = moving[:, 1].long()
    owners = contacts.owners.gather(1, mobile_slot[:, None]).squeeze(1)
    rows = torch.arange(len(owners), device=owners.device)
    point = packet['surface'][:, rows, mobile_slot]
    lever = point - state.x[:, owners]
    outward = contacts.normal * (2 * mobile_slot[:, None] - 1)
    point_rate = state.v[:, owners] + torch.linalg.cross(state.omega[:, owners], lever)
    normal_rate = (point_rate * outward).sum(-1)
    loaded = ((packet['start_depth'] > 0.) & packet['active'] &
              (packet['normal_load'] > 0.) & (normal_rate.abs() <= 4 * gravity_size * dt))
    fixed_slot = 1 - mobile_slot
    fixed = contacts.owners.gather(1, fixed_slot[:, None]).squeeze(1)
    stationary = ((state.v[:, fixed] == 0.).all(-1) & (state.omega[:, fixed] == 0.).all(-1)
                  & (contacts.surface_velocity == 0.).all(-1))
    supporting = loaded & stationary & (moving.sum(-1) == 1) & ((outward @ up) > .95)

    axis = torch.nn.functional.one_hot(up.abs().argmin(), 3).to(up)
    horizontal = torch.linalg.cross(up, axis)
    horizontal = horizontal / horizontal.norm().clamp_min(1e-20)
    coordinates = torch.stack((lever @ horizontal, lever @ torch.linalg.cross(up, horizontal)), -1)
    count = state.x.new_zeros(len(state.x), scene.n).index_add(1, owners, supporting.to(state.x))
    total = state.x.new_zeros(len(state.x), scene.n, 2).index_add(1, owners, coordinates * supporting[..., None])
    products = torch.stack((coordinates[..., 0].square(), coordinates.prod(-1), coordinates[..., 1].square()), -1)
    moments = state.x.new_zeros(len(state.x), scene.n, 3).index_add(1, owners, products * supporting[..., None])
    mean = total / count.clamp_min(1.)[..., None]
    xx, xy, yy = (moments / count.clamp_min(1.)[..., None]).unbind(-1)
    a, b = mean.unbind(-1)
    xx, xy, yy = xx - a.square(), xy - a * b, yy - b.square()
    # A lone vertex, an edge, or many duplicates of one witness cannot
    # supply a supporting patch.
    patch = (count >= 3) & (xx * yy - xy.square() > .002 * (xx + yy).square())
    impulse = packet['normal_load'] * contacts.mu * dt * supporting
    maximum = state.x.new_zeros(len(state.x), scene.n).index_add(1, owners, impulse)
    maximum = maximum / scene.mass.clamp_min(1e-20) * patch
    tangent = state.v - (state.v * up).sum(-1, keepdim=True) * up
    fraction = (maximum / tangent.norm(dim=-1).clamp_min(1e-20)).clamp(0., 1.)
    velocity = state.v - fraction[..., None] * tangent
    return State(state.x, state.q, velocity, state.omega, state.history), int((fraction > 0).sum())
