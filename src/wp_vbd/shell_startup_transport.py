"""Learn a transport envelope for the passage of an initial clamp disturbance."""

import torch
from torch import nn


class ClampedStartupTransport(nn.Module):
    schema = 'clamped_startup_transport_v1'

    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(),
                                     nn.Linear(32, 1))

    def forward(self, chart, pose, command, material, dt):
        sides = [0, -1]
        relative = command[:, :, sides] - chart.rest[:, sides]
        change = (command[:, :, sides] - pose[:, :, sides]) / dt
        clamp_displacement = relative.square().sum(1).mean(-1).sqrt()
        clamp_speed = change.square().sum(1).mean((-1, -2)).sqrt()
        fraction = chart.continuous[:, 0, :, 0]
        distance = 2. * fraction.minimum(1. - fraction)
        width = chart.rest[:, 0].diff(dim=-1).norm(dim=0).sum().clamp_min(1e-6)
        context = torch.cat((clamp_displacement.mean(-1, keepdim=True) / width, clamp_speed[:, None],
                             material - 1.), dim=-1)
        features = torch.cat((context[:, None].expand(-1, chart.size[0], -1),
                              distance[..., None].expand(len(pose), -1, -1)), dim=-1)
        return self.readout(features)[..., 0], clamp_displacement.amax(-1) / width


def bound_startup_transport(head, chart, pose, command, material, proposed, terminal, dt, *,
                            released_clamp_displacement=.30):
    """Keep the learned direction and limit transport ahead of the observed wave."""
    log_speed, amplitude = head(chart, pose, command, material, dt)
    deformation = (pose - chart.rest).square().sum(1).mean((1, 2)).sqrt()
    blend_range = min(.08, released_clamp_displacement / 3.)
    early_command = ((released_clamp_displacement - amplitude) / blend_range).clamp(0., 1.)
    early_shape = ((.10 - deformation) / .04).clamp(0., 1.)
    active = early_command * early_shape
    speed_limit = (.018 + 1.5 * torch.expm1(log_speed.clamp(0., 6.)) / 35.)

    def limited(field):
        speed = field.square().sum(1).mean(-1).sqrt()
        factor = (speed_limit / speed.clamp_min(1e-12)).clamp_max(1.)
        return field * (1. - active[:, None] * (1. - factor))[:, None, :, None]

    transport = (proposed - pose) / dt
    dx = (limited(transport) - transport) * dt * chart.mobile_grid
    dv = (limited(terminal) - terminal) * chart.mobile_grid
    return dx, dv
