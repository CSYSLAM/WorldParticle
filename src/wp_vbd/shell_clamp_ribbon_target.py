"""Learn the transverse modes that a loaded clamped shell tends toward."""

import torch
from torch import nn
from torch.nn import functional as F


def clamp_angle(grid):
    width = grid[:, :, [0, -1], -1] - grid[:, :, [0, -1], 0]
    return torch.atan2(width[:, 2], width[:, 1])


def continuous_angle(measured, commanded):
    turns = ((commanded - measured) / (2. * torch.pi)).round()
    return measured + (2. * torch.pi) * turns


def rotate_field(coefficients, angle):
    axial, across, normal = coefficients.unflatten(1, (3, -1)).unbind(1)
    cosine, sine = angle.cos(), angle.sin()
    return torch.stack((axial, cosine * across - sine * normal,
                        sine * across + cosine * normal), dim=1).flatten(1, 2)


def preserve_closest_gaps(scene, dx, depth):
    """Remove extra inward modal displacement on real close self-contact rows."""
    contact = scene.candidates.self_contacts
    selected = torch.where(depth[0] > -.0006)[0]
    if not len(selected):
        return dx
    ids = contact.ports.ids[selected]
    weights = contact.ports.weights[selected]
    active_owners = (weights > 0.).any(1) & scene.movable[ids]
    derivative = (weights[:, 1] - weights[:, 0])[..., None] * contact.normal[selected, None]
    inverse = scene.mass[ids].clamp_min(1e-20).reciprocal() * active_owners
    direction = derivative * inverse[..., None]
    mobility = (direction * derivative).sum(dim=(-1, -2))
    inward = -(dx[:, ids] * derivative).sum(dim=(-1, -2))
    demand = inward - .5 * (-depth[:, selected]).clamp_min(0.)
    active = (demand[0] > 0.) & (mobility > 0.)
    if not bool(active.any()):
        return dx
    owners = ids.flatten()
    degrees = dx.new_zeros(dx.shape[:2]).index_add(1, owners, (active[:, None] & active_owners).flatten().to(dx)[None])
    scale = degrees[:, ids].amax(-1).clamp_min(1.)
    strength = torch.where(active, demand / (scale * mobility).clamp_min(1e-20), 0.)
    change = torch.zeros_like(dx).index_add(1, owners, (strength[..., None, None] * direction).flatten(1, 2))
    return dx + change


class ClampRibbonTarget(nn.Module):
    """Provide a transverse restoring target conditioned on physical clamp motion."""

    schema = 'clamped_shell_ribbon_restoring_target_v1'

    def __init__(self, modes, channels):
        super().__init__()
        self.modes = modes
        self.stem = nn.Conv1d(14, channels, 1)
        self.layers = nn.ModuleList(nn.Conv1d(channels, channels, 3, dilation=d, padding=d)
                                    for d in (1, 2, 4, 8, 4))
        self.head = nn.Conv1d(channels, 3 * (modes - 1), 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, projection, pose, angle, angular_rate, material):
        coordinate = projection.coordinate.expand(len(pose), -1, -1)
        direction = torch.lerp(angle[:, :1, None], angle[:, 1:, None], coordinate)
        mean = pose.unflatten(1, (3, self.modes))[:, :, 0]
        neutral = projection.rest.unflatten(1, (3, self.modes))
        center = mean - neutral[:, :, 0]
        boundary = torch.cat((angle / torch.pi, angular_rate * .5, material.log()), dim=1)
        features = torch.cat((coordinate, direction.sin(), direction.cos(), direction / torch.pi,
                              6. * center, boundary[..., None].expand(-1, -1, pose.shape[-1])), dim=1)
        value = F.silu(self.stem(features))
        for layer in self.layers:
            value = value + .5 * F.silu(layer(value))
        change = .32 * self.head(value).tanh()
        rest_modes = neutral[:, :, 1:].flatten(1, 2)
        width = rotate_field(rest_modes + change, direction)
        original = pose.unflatten(1, (3, self.modes))
        fitted = width.unflatten(1, (3, self.modes - 1))
        geometry = torch.cat((original[:, :, :1], fitted), dim=2).flatten(1, 2)
        return torch.where(projection.mobile, geometry, pose)
