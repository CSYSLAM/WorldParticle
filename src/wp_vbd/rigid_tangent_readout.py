"""A bounded learned approximation to the largest tangential mobility."""
import torch
from torch import nn


def tangent_inputs(inverse_inertia, inverse_mass, lever, normal):
    spin = torch.linalg.cross(lever.expand_as(normal), normal)
    moment = (inverse_inertia @ lever[..., None])[..., 0]
    normal_energy = (spin * (inverse_inertia @ spin[..., None])[..., 0]).sum(-1)
    inertia_trace = inverse_inertia.diagonal(dim1=-2, dim2=-1).sum(-1)
    lever_size = lever.square().sum(-1)
    # Trace of the rotational mobility restricted to the tangent plane.
    # Its two eigenvalues are nonnegative, so the largest is in [trace/2, trace].
    rotational_trace = (lever_size * inertia_trace - (lever * moment).sum(-1) - normal_energy).clamp_min(0.)
    trace = rotational_trace.sum(-1)
    share = rotational_trace / trace.clamp_min(1e-30)[..., None]
    mass = inverse_mass.sum(-1)
    isotropic_peak = lever_size * inertia_trace / 3
    prior = (isotropic_peak.sum(-1) / trace.clamp_min(1e-30)).clamp(.5, 1.)
    anisotropy = inverse_inertia.square().sum((-1, -2)) / inertia_trace.square().clamp_min(1e-30)
    alignment = (lever * normal).sum(-1).square() / lever_size.clamp_min(1e-30)
    features = torch.stack((prior, share.amax(-1), (share * alignment).sum(-1),
                            (share * anisotropy).sum(-1), (share * anisotropy).amax(-1),
                            normal_energy.sum(-1) / (normal_energy.sum(-1) + trace).clamp_min(1e-30),
                            trace / (mass + trace).clamp_min(1e-30)), -1)
    return features.float(), mass, trace


class RigidTangentReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def forward(self, features):
        delta = .25 * self.coefficients(features)[..., 0].tanh()
        return (features[..., 0] + delta).clamp(.5, 1.)
