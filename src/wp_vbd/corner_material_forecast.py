"""Learned free-panel response conditioned on measured finger motion."""

import torch
from torch import nn


MATERIAL_KEYS = ('membrane_stiffness', 'bending_stiffness', 'membrane_damping',
                 'bending_damping', 'friction', 'table_contact_friction')
MATERIAL_REFERENCE = (600., .00005, .004, .000006, 2., 2.)


class CornerMaterialForecast(nn.Module):
    schema = 'free_shell_measured_gripper_material_forecast_v1'

    def __init__(self, basis, scale):
        super().__init__()
        self.register_buffer('basis', basis)
        self.register_buffer('scale', scale)
        modes = basis.shape[1]
        self.equilibrium = nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 96),
                                         nn.SiLU(), nn.Linear(96, modes))
        self.response = nn.Sequential(nn.Linear(2 * modes + 24, 128), nn.SiLU(),
                                      nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, modes))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def components(self, field):
        return (field.flatten(-2) @ self.basis) / self.scale

    def field(self, components):
        return ((components * self.scale) @ self.basis.T).reshape(*components.shape[:-1], -1, 3)

    @staticmethod
    def controls(jaw, next_jaw, jaw_rate, origin, material):
        return torch.cat(((8. * (jaw - origin)).flatten(-2), (4. * jaw_rate).flatten(-2),
                          (100. * (next_jaw - jaw)).flatten(-2), 4. * material), dim=-1)

    def forward(self, position, velocity, controls):
        target = self.equilibrium(controls)
        residual = self.response(torch.cat((position, velocity * 8., controls), dim=-1))
        return .66 * velocity + .09 * (target - position) + .16 * residual.tanh(), target

    def correction(self, rest, present, velocity, jaw, next_jaw, jaw_rate, material, interval):
        controls = self.controls(jaw, next_jaw, jaw_rate, rest[:1], material)
        position = self.components(present - rest)
        normalized_rate = self.components(velocity / 120.)
        increment, target = self(position, normalized_rate, controls)
        return self.field(increment) * (120. * interval), rest + self.field(target)
