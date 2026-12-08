"""Measure saved deformable-body energy during externally driven tasks."""

import numpy as np
import torch

from wp_vbd.mixed_physics import stable_elastic_density, tet_distortion
from wp_vbd.multirate_objective import RolloutObjective


def sample(model, positions, velocities, times):
    x = torch.as_tensor(positions, dtype=torch.float64)
    v = torch.as_tensor(velocities, dtype=torch.float64)
    mass = torch.as_tensor(model.particle_mass.numpy(), dtype=x.dtype)
    tet = torch.as_tensor(model.tet_indices.numpy(), dtype=torch.long)
    inverse_rest = torch.as_tensor(model.tet_poses.numpy(), dtype=x.dtype)
    material = torch.as_tensor(model.tet_materials.numpy(), dtype=x.dtype)
    gravity = torch.as_tensor(model.gravity.numpy().reshape(3), dtype=x.dtype)
    gradient = RolloutObjective.deformation_gradient(x, tet, inverse_rest)
    mu, lam = material[:, 0], material[:, :2].sum(-1)
    volume = 1 / (6 * torch.linalg.det(inverse_rest).abs())
    determinant = torch.linalg.det(gradient)
    density = stable_elastic_density(gradient, determinant, mu, lam)
    # Subtract the density of isotropic deformation with the same volume.
    # The remainder measures distortion independently of uniform compression.
    distortion = .5 * mu * tet_distortion(gradient, determinant)
    deviatoric = ((distortion - distortion[0]) * volume).sum(-1)
    elastic = ((density - density[0]) * volume).sum(-1)
    kinetic = .5 * (v.square().sum(-1) * mass).sum(-1)
    gravitational = -((x - x[:1]) * gravity * mass[None, :, None]).sum((1, 2))
    mechanical = kinetic + gravitational + elastic
    energy = torch.stack((kinetic, gravitational, elastic, mechanical, deviatoric, elastic - deviatoric), dim=-1).numpy()
    return energy, np.asarray(times, dtype=np.float64)


def peaks(energy, times):
    if not np.isfinite(energy).all():
        return {'finite': False}
    names = ('kinetic', 'gravitational_change', 'elastic_change', 'mechanical_relative_potential',
             'deviatoric_elastic_change', 'volumetric_elastic_change')
    maxima = {}
    for values, name in zip(energy.T, names, strict=True):
        at = int(values.argmax())
        maxima[f'peak_{name}_j'] = float(values[at])
        maxima[f'peak_{name}_time_s'] = float(times[at])
    return {'finite': True, **maxima}
