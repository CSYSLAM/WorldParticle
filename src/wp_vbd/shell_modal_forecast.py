"""Compact recurrent head for a clamped panel's free material modes."""

import torch
from torch import nn
from torch.nn import functional as F

from .shell_clamp_ribbon_target import clamp_angle, continuous_angle


def subtract_carrier(chart, grid):
    carrier = torch.lerp(grid[:, :, :1], grid[:, :, -1:], chart.continuous[:, :1])
    return grid - carrier, carrier


def retarget_modes(basis, size):
    full_resolution = round((len(basis) / 3) ** .5)
    if 3 * full_resolution**2 != len(basis):
        raise ValueError('A square source panel is needed to transfer the learned chart')
    if size == (full_resolution, full_resolution):
        return basis, basis
    images = basis.T.reshape(-1, 3, full_resolution, full_resolution)
    resized = F.interpolate(images, size=size, mode='bilinear', align_corners=True).flatten(1)
    return resized.T.contiguous(), torch.linalg.pinv(resized)


def spin_chart(chart, field, angles):
    along = chart.continuous[:, 0]
    frame = torch.lerp(angles[:, :1, None], angles[:, 1:, None], along)
    cosine, sine = frame.cos(), frame.sin()
    axial, transverse, normal = field.unbind(1)
    return torch.stack((axial, cosine * transverse - sine * normal,
                        sine * transverse + cosine * normal), dim=1)


class ShellModalForecast(nn.Module):
    schema = 'clamped_shell_causal_modal_forecast_v1'

    def __init__(self, modes, width=128):
        super().__init__()
        self.equilibrium = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width),
                                        nn.SiLU(), nn.Linear(width, modes))
        self.motion = nn.Sequential(nn.Linear(2 * modes + 7, width), nn.SiLU(), nn.Linear(width, width),
                                   nn.SiLU(), nn.Linear(width, modes))
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)

    def forward(self, current, previous, boundary):
        target = self.equilibrium(boundary)
        velocity = current - previous
        # The equilibrium corrects slow rollout drift. The learned
        # residual adjusts transport directly in the observed state.
        transport = self.motion(torch.cat((current, velocity * 12., boundary), dim=-1)).tanh() * .18
        return current + .55 * velocity + .08 * (target - current) + transport

    def trial_target(self, chart, basis, encode, scale, actual, rates, next_command, angle_guess, material, dt,
                     *, previous_pose=None):
        packed = chart.pack(actual)
        command = chart.pack(next_command)
        rate = chart.pack(rates)
        base, _ = subtract_carrier(chart, packed)
        previous_world = packed - rate / 60. if previous_pose is None else chart.pack(previous_pose)
        predicted_previous, _ = subtract_carrier(chart, previous_world)
        current = base.flatten(1) @ encode / scale
        previous = predicted_previous.flatten(1) @ encode / scale
        observed = clamp_angle(command)
        angle = continuous_angle(observed, angle_guess)
        old_angle = continuous_angle(clamp_angle(packed), angle)
        measured_rate = (angle - old_angle) / dt
        control = torch.cat((angle / torch.pi, .5 * measured_rate, 4. * material.log()), dim=-1)
        following = self(current, previous, control)
        delta = ((following - current) * scale) @ basis.T
        return chart.unpack(delta.reshape_as(packed)).to(actual) * (60. * dt)


class CorotatingShellModalForecast(ShellModalForecast):
    """Learn transverse motion in the chart defined by the rotating boundaries."""

    schema = 'clamped_shell_corotating_causal_modal_forecast_v1'

    def __init__(self, modes, width=144):
        nn.Module.__init__(self)
        conditioning = 19
        self.equilibrium = nn.Sequential(nn.Linear(conditioning, width), nn.SiLU(), nn.Linear(width, width),
                                         nn.SiLU(), nn.Linear(width, modes))
        self.motion = nn.Sequential(nn.Linear(2 * modes + conditioning, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, modes))
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)

    @staticmethod
    def chart_controls(boundary):
        angles = boundary[..., :2] * torch.pi
        sequence = angles[..., None] * angles.new_tensor([.5, 1., 2.])
        return torch.cat((boundary, sequence.sin().flatten(-2), sequence.cos().flatten(-2)), dim=-1)

    def equilibrium_target(self, boundary):
        return self.equilibrium(self.chart_controls(boundary))

    def forward(self, current, previous, boundary):
        signal = self.chart_controls(boundary)
        target = self.equilibrium(signal)
        velocity = current - previous
        transport = self.motion(torch.cat((current, velocity * 12., signal), dim=-1)).tanh() * .20
        return current + .58 * velocity + .12 * (target - current) + transport

    def trial_target(self, chart, basis, encode, scale, actual, rates, next_command, angle_guess, material, dt,
                     *, previous_pose=None):
        packed = chart.pack(actual)
        command = chart.pack(next_command)
        previous_world = packed - chart.pack(rates) / 60. if previous_pose is None else chart.pack(previous_pose)
        base, carrier = subtract_carrier(chart, packed)
        prior, _ = subtract_carrier(chart, previous_world)
        _, next_carrier = subtract_carrier(chart, command)
        next_angle = continuous_angle(clamp_angle(command), angle_guess)
        old_angle = continuous_angle(clamp_angle(packed), next_angle)
        prior_angle = continuous_angle(clamp_angle(previous_world), old_angle)
        current = spin_chart(chart, base, -old_angle).flatten(1) @ encode / scale
        previous = spin_chart(chart, prior, -prior_angle).flatten(1) @ encode / scale
        rate = (next_angle - old_angle) / dt
        controller_angle = old_angle + rate / 60.
        control = torch.cat((controller_angle / torch.pi, .5 * rate, 4. * material.log()), dim=-1)
        following = self(current, previous, control)
        target = ((following * scale) @ basis.T).reshape_as(packed)
        projected = spin_chart(chart, target, controller_angle)
        change = (projected - base) * (60. * dt) + next_carrier - carrier
        return chart.unpack(change).to(actual)
