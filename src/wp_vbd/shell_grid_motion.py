"""A multiscale learned motion readout on the material chart of a clamped shell."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .shell_contact_stability import two_clamp_plan


class ClampedShellChart:
    def __init__(self, rest, faces, pins):
        rest = rest.float()
        self.count = len(rest)
        self.pins = pins
        self.movable = torch.ones(len(rest), device=rest.device, dtype=torch.bool)
        self.movable[pins] = False
        scene = SimpleNamespace(rest_x=rest, triangles=faces, fixed_particle_ids=pins,
                                movable=self.movable, n=self.count)
        plan = two_clamp_plan(scene)
        if plan is None:
            raise ValueError('The shell motion chart needs two connected fixed edges')
        _, groups, directions, _ = plan
        center = [rest[pins[group]].mean(0) for group in groups]
        axis = F.normalize(center[1] - center[0], dim=0)
        first, last = pins[directions[0]]
        direction = rest[last] - rest[first]
        across = F.normalize(direction - axis * (direction @ axis), dim=0)
        self.axes = torch.stack((axis, across, torch.linalg.cross(axis, across)), dim=-1).float()
        local = (rest.float() - center[0].float()) @ self.axes
        lower, upper = local[:, :2].amin(0), local[:, :2].amax(0)
        normalized = (local[:, :2] - lower) / (upper - lower).clamp_min(1e-8)
        resolution = [len(torch.unique((normalized[:, column] * 1e5).round())) for column in (0, 1)]
        grid_index = (normalized * normalized.new_tensor([size - 1 for size in resolution])).round().long()
        all_codes = grid_index[:, 0] * resolution[1] + grid_index[:, 1]
        self.order = all_codes.argsort()
        self.inverse = self.order.argsort()
        if self.count != resolution[0] * resolution[1] or not torch.equal(
                all_codes[self.order], torch.arange(self.count, device=rest.device)):
            raise ValueError('The material chart must be a complete rectangular grid')
        self.size = tuple(resolution)
        self.rest = self.pack(rest)
        self.continuous = normalized[self.order].T.reshape(1, 2, *self.size)
        self.mobile_grid = self.movable[self.order].reshape(1, 1, *self.size)
        if self.mobile_grid[:, :, [0, -1]].any() or not self.mobile_grid[:, :, 1:-1].all():
            raise ValueError('The two outer material edges must be the prescribed vertices')

    def pack(self, field):
        local = field.float() @ self.axes
        return local[..., self.order, :].transpose(-2, -1).unflatten(-1, self.size)

    def unpack(self, grid):
        local = grid.flatten(-2).transpose(-2, -1)[..., self.inverse, :]
        return local @ self.axes.T

    def features(self, pose, rate, previous, following, material, dt):
        span = self.continuous.expand(len(pose), -1, -1, -1)
        last_edge = previous[:, :, [0, -1]] - self.rest[:, [0, -1]]
        delta_edge = (following[:, :, [0, -1]] - previous[:, :, [0, -1]]) / dt
        # Conditioning both sides at every material coordinate lets the
        # network learn long-wavelength torsion and local folds together.
        def broadcast(edge):
            return edge.flatten(1, 2).unsqueeze(2).expand(-1, -1, self.size[0], -1)

        material = (material - 1.)[:, :, None, None].expand(-1, -1, *self.size)
        interval = torch.ones_like(span[:, :1]) * (60. * dt)
        return torch.cat((pose - self.rest, rate, broadcast(last_edge), broadcast(delta_edge),
                          span, material, interval), dim=1)


def _block(inputs, outputs, dilation=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=dilation, dilation=dilation), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.SiLU())


class ClampedShellMotion(nn.Module):
    """Predict both physical displacement rate and terminal material velocity."""

    schema = 'clamped_shell_multiscale_motion_v1'
    input_channels = 24

    def __init__(self, channels=24):
        super().__init__()
        self.fine = _block(self.input_channels, channels)
        self.middle = _block(channels, channels * 2)
        self.wide = _block(channels * 2, channels * 2, dilation=2)
        self.combine_middle = _block(channels * 4, channels)
        self.combine_fine = _block(channels * 2, channels)
        self.output = nn.Conv2d(channels, 6, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def down(field):
        return F.avg_pool2d(field, 2, ceil_mode=True)

    @staticmethod
    def up(field, target):
        return F.interpolate(field, size=target.shape[-2:], mode='bilinear', align_corners=True)

    def local_features(self, chart, pose, rate, command, material, dt):
        return chart.features(pose, rate, pose, command, material, dt), None

    def forward(self, chart, pose, rate, command, material, dt):
        features, activity = self.local_features(chart, pose, rate, command, material, dt)
        fine = self.fine(features)
        middle = self.middle(self.down(fine))
        wide = self.wide(self.down(middle))
        joined = self.combine_middle(torch.cat((middle, self.up(wide, middle)), dim=1))
        encoded = self.combine_fine(torch.cat((fine, self.up(joined, fine)), dim=1))
        response = self.output(encoded).tanh()
        if activity is not None:
            response = response * activity
        transport, terminal = (response * (.65 * 60. * dt)).chunk(2, dim=1)
        next_pose = torch.where(chart.mobile_grid, pose + dt * (rate + transport), command)
        next_rate = torch.where(chart.mobile_grid, rate + terminal, (command - pose) / dt)
        return next_pose, next_rate


class ClampedShellStrainMotion(ClampedShellMotion):
    """Condition the shared motion readout on intrinsic strain and curvature."""

    schema = 'clamped_shell_strain_motion_v2'
    input_channels = 39

    def local_features(self, chart, pose, rate, command, material, dt):
        base, _ = super().local_features(chart, pose, rate, command, material, dt)

        def directional(field, reference, axis):
            spacing = reference.diff(dim=axis).norm(dim=1, keepdim=True).clamp_min(1e-8)
            return field.diff(dim=axis) / spacing

        du = directional(pose, chart.rest[None], 2)
        dv = directional(pose, chart.rest[None], 3)
        tangent_first = F.pad(du, (0, 0, 0, 1), mode='replicate')
        tangent_second = F.pad(dv, (0, 1, 0, 0), mode='replicate')
        strain = torch.cat((tangent_first.square().sum(1, keepdim=True) - 1.,
                            tangent_second.square().sum(1, keepdim=True) - 1.,
                            (tangent_first * tangent_second).sum(1, keepdim=True)), dim=1)
        twist = torch.cat((F.pad(du.diff(dim=2), (0, 0, 1, 1), mode='replicate'),
                           F.pad(dv.diff(dim=3), (1, 1, 0, 0), mode='replicate')), dim=1)
        rate_gradient = torch.cat((F.pad(rate.diff(dim=2), (0, 0, 0, 1), mode='replicate'),
                                   F.pad(rate.diff(dim=3), (0, 1, 0, 0), mode='replicate')), dim=1)
        fraction = chart.continuous[:, :1]
        speed = (command[:, :, [0, -1]] - pose[:, :, [0, -1]]).norm(dim=1, keepdim=True) / dt
        boundary = speed[:, :, :1] * (-fraction / .075).exp() + speed[:, :, 1:] * ((fraction - 1.) / .075).exp()
        activity = (3. * strain.norm(dim=1, keepdim=True) + 2. * twist.norm(dim=1, keepdim=True)
                    + rate.norm(dim=1, keepdim=True) + 4. * boundary).clamp(0., 1.)
        return torch.cat((base, 4. * strain, 4. * twist, 2. * rate_gradient), dim=1), activity
