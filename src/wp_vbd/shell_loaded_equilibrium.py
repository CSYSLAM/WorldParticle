"""Spatial basis for the normal deflection outside a finite support patch."""

import torch

from .shell_unloaded_equilibrium import panel_basis


def load_modes(rest, center, axes):
    waves, span = panel_basis(rest, axes)
    offset = (rest - center) @ axes
    distance = offset.norm(dim=-1) / span
    radius = distance.new_tensor([.13, .24, .38])
    envelope = waves[:, :1]
    radial = torch.exp(-distance[:, None].square() / radius.square())
    return torch.cat((envelope * radial, envelope * radial * offset[:, :1] / span,
                      envelope * radial * offset[:, 1:] / span), dim=-1), span
