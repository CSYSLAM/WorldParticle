"""Material-conditioned, low-dimensional normal motion of an unloaded panel."""

import torch


def panel_basis(rest, axes):
    planar = rest @ axes
    lower, upper = planar.amin(0), planar.amax(0)
    extent = upper - lower
    if bool((extent <= 0.).any()):
        raise ValueError('The panel needs a finite two-dimensional rest domain')
    uv = ((planar - lower) / extent).clamp(0., 1.)
    wave_numbers = uv.new_tensor([[1, 1], [1, 3], [3, 1], [3, 3]])
    waves = (torch.pi * uv[:, None] * wave_numbers).sin().prod(-1)
    return waves, extent.prod().sqrt()


def panel_scale(stiffness, span):
    return .25 / span * (300. / stiffness).pow(1. / 3.)


def decay(value, rate, target, response, dt):
    """Advance the learned damped normal mode over one physical interval."""
    residual = value - target
    tangent = rate + response * residual
    attenuation = torch.exp(-response * dt)
    return target + attenuation * (residual + dt * tangent), attenuation * (rate - response * dt * tangent)
