"""Learn longitudinal cloth dynamics in a low-order material cross-section basis."""

import torch
from torch import nn
from torch.nn import functional as F


class RibbonProjection:
    def __init__(self, chart, modes):
        self.chart = chart
        width = chart.size[1]
        if not 2 <= modes <= width:
            raise ValueError('The number of ribbon modes must fit the material width')
        slot = torch.arange(width, dtype=chart.rest.dtype, device=chart.rest.device) + .5
        harmonic = torch.arange(modes, dtype=slot.dtype, device=slot.device)
        self.basis = (torch.pi / width * slot[:, None] * harmonic).cos()
        self.basis[:, 1:] *= 2.**.5
        self.rest = self.encode(chart.rest[None])
        self.coordinate = chart.continuous[:, :1, :, 0]
        self.mobile = chart.mobile_grid[:, :, :, 0]

    def encode(self, grid):
        modes = grid @ (self.basis / len(self.basis))
        return modes.transpose(-1, -2).flatten(1, 2)

    def lift(self, coefficients):
        modes = coefficients.unflatten(1, (3, self.basis.shape[1])).transpose(-1, -2)
        return modes @ self.basis.T


class RibbonMotion(nn.Module):
    """Advance the spanwise shape modes from the current material state and clamps."""

    schema = 'clamped_ribbon_mode_motion_v1'

    def __init__(self, modes=8, channels=64):
        super().__init__()
        count = 3 * modes
        width = 6 * count + 5
        self.stem = nn.Conv1d(width, channels, 1)
        self.blocks = nn.ModuleList(nn.Conv1d(channels, channels, 3, dilation=d, padding=d)
                                    for d in (1, 2, 4, 8, 4))
        self.head = nn.Conv1d(channels, 2 * count, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, projection, pose, rate, command, material, dt):
        rest = projection.rest
        edges = [0, -1]
        offset = command[:, :, edges] - rest[:, :, edges]
        speed = (command[:, :, edges] - pose[:, :, edges]) / dt
        width = pose.shape[-1]

        def broadcast(edge):
            return edge.flatten(1, 2)[..., None].expand(-1, -1, width)

        coordinate = projection.coordinate.expand(len(pose), -1, -1)
        interval = torch.full_like(coordinate, 60. * dt)
        material = (material - 1.)[..., None].expand(-1, -1, width)
        features = torch.cat((4. * (pose - rest), rate, 4. * broadcast(offset), broadcast(speed),
                              coordinate, interval, material), dim=1)
        value = F.silu(self.stem(features))
        for layer in self.blocks:
            value = value + .5 * F.silu(layer(value))
        transport_increment, terminal_increment = (.52 * 60. * dt * self.head(value).tanh()).chunk(2, dim=1)
        position = torch.where(projection.mobile, pose + dt * (rate + transport_increment), command)
        velocity = torch.where(projection.mobile, rate + terminal_increment, (command - pose) / dt)
        return position, velocity
