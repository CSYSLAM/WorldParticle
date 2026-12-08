"""Co-rotating material-node response supervised on VBD strain and velocity."""

import torch
from torch import nn
from torch.nn import functional as F

from .material_momentum_readout import DT, local_frame, mean, surface_gaps
from . import math3d as so3


def build_topology(rest, tets, tet_inverse, geometry):
    if rest.shape != (len(geometry['mass']), 3) or not len(tets):
        raise ValueError('A nonempty tetrahedral material topology is required')
    if bool(((tets < 0) | (tets >= len(rest))).any()):
        raise ValueError('Strain readout requires one fully movable material object')
    weight = geometry['weights']
    rest = rest.float()
    rest = rest - mean(rest, geometry)
    adjacency = torch.zeros(len(rest), len(rest), dtype=rest.dtype, device=rest.device)
    adjacency[tets[:, :, None], tets[:, None, :]] = 1.
    adjacency.fill_diagonal_(0.)
    incidence = rest.new_zeros(len(rest), len(tets))
    incidence[tets, torch.arange(len(tets), device=rest.device)[:, None]] = 1.
    return {
        'rest': rest, 'tetrahedra': tets, 'tet_inverse': tet_inverse.float(),
        'neighbors': adjacency / adjacency.sum(-1, keepdim=True).clamp_min(1.),
        'incident_tets': incidence / incidence.sum(-1, keepdim=True).clamp_min(1.),
        'extent': rest.norm(dim=-1).amax().clamp_min(1e-5),
    }


def gradient(points, tets, inverse):
    x = points[..., tets, :]
    return (x[..., 1:, :] - x[..., :1, :]).transpose(-1, -2) @ inverse


def fit_rigid(shape, rest, weights):
    """Separate the current bulk rotation without SVD gradients."""
    with torch.no_grad():
        covariance = (shape.transpose(-1, -2) * weights[:, None]) @ rest
        u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
        sign = torch.linalg.det(u @ vh).sign()
        correction = torch.cat((torch.ones_like(sign[:, None]).expand(-1, 2), sign[:, None]), -1)
        rotation = (u * correction[..., None, :]) @ vh
        return rest @ rotation.transpose(-1, -2)


def angular_component(position, vector, weights):
    weighted = position * weights[..., None]
    product = position.transpose(-1, -2) @ weighted
    trace = product.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, dtype=position.dtype, device=position.device)
    inertia = (trace + 1e-8)[..., None, None] * eye - product
    angular = torch.linalg.cross(weighted, vector).sum(-2)
    cofactor = so3.cofactor(inertia)
    determinant = (inertia[..., 0] * cofactor[..., 0]).sum(-1)
    return (cofactor.transpose(-1, -2) @ angular[..., None])[..., 0] / determinant.clamp_min(1e-24)[..., None]


def without_rotation(position, vector, weights):
    spin = angular_component(position, vector, weights)
    return vector - torch.linalg.cross(spin[:, None], position)


class MaterialStrainReadout(nn.Module):
    """Advance local material deformation separately from mass-center motion."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(27, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.transition = nn.Sequential(nn.Linear(192, 80), nn.SiLU(), nn.Linear(80, 64), nn.SiLU())
        self.response = nn.Linear(64, 6)
        nn.init.zeros_(self.response.weight)
        nn.init.zeros_(self.response.bias)

    def forward(self, shape, velocity, center, jaw_x, jaw_q, jaw_v, geometry, topology, *, contact=None, dt=DT):
        rest = topology['rest']
        weights = geometry['weights'].expand(len(shape), -1)
        rigid0 = fit_rigid(shape, rest, weights)
        points = shape + center[:, None]
        if contact is None:
            contact = local_frame(jaw_x), *surface_gaps(points, jaw_x, jaw_q, geometry)
        frame, gaps, floor_gap = contact
        wrist_rate = jaw_v.mean(-2)
        jaw_delta = jaw_x[:, 1] - jaw_x[:, 0]
        aperture_rate = ((jaw_v[:, 1] - jaw_v[:, 0]) * F.normalize(jaw_delta, dim=-1)).sum(-1)
        spin = angular_component(shape, velocity, weights).clamp(-8., 8.)
        jaw_support = (1. - gaps.amin(-1).amax(-1) / .003).clamp(0., 1.)
        table_support = (1. - floor_gap.amin(-1) / .001).clamp(0., 1.)
        support = torch.maximum(jaw_support, table_support)
        friction = geometry['condition'][..., -1].expm1()
        angular_rate = spin / (1. + .6 * friction * support)[:, None]
        rigid1 = so3.rotate(so3.exp(dt * angular_rate)[:, None], rigid0)
        spin_velocity = torch.linalg.cross(spin[:, None], shape)
        jacobian = gradient(shape, topology['tetrahedra'], topology['tet_inverse'])
        invariants = torch.stack((torch.linalg.det(jacobian) - 1., jacobian.square().sum((-1, -2)) / 3. - 1.), -1)
        node_invariants = topology['incident_tets'] @ invariants
        condition = geometry['condition'].expand(len(shape), -1)
        context = torch.cat((wrist_rate[:, None] @ frame, aperture_rate[:, None, None]), -1)
        scalars = torch.cat((gaps.transpose(-1, -2) / .004, floor_gap[..., None] / .006,
                             node_invariants, condition[:, None].expand(-1, shape.shape[1], -1)), -1)
        local = torch.cat((
            rigid0 @ frame / topology['extent'], (shape - rigid0) @ frame / .004,
            (velocity - spin_velocity) @ frame / .08,
            (points - jaw_x.mean(-2)[:, None]) @ frame / topology['extent'],
            spin_velocity @ frame / .08, context.expand(-1, shape.shape[1], -1) / .12,
            scalars,
        ), -1)
        features = self.encode(local.clamp(-6., 6.))
        near = topology['neighbors'] @ features
        pooled = features.mean(dim=1, keepdim=True).expand_as(features)
        out = self.response(self.transition(torch.cat((features, near, pooled), -1))).tanh()
        displacement = (out[..., :3] * .007) @ frame.transpose(-1, -2)
        residual_rate = (out[..., 3:] * .22) @ frame.transpose(-1, -2)
        displacement = displacement - mean(displacement, geometry)[:, None]
        residual_rate = residual_rate - mean(residual_rate, geometry)[:, None]
        out_shape = rigid1 + without_rotation(rigid1, displacement, weights)
        out_rate = torch.linalg.cross(angular_rate[:, None], out_shape) + without_rotation(
            out_shape, residual_rate, weights)
        return out_shape - mean(out_shape, geometry)[:, None], out_rate - mean(out_rate, geometry)[:, None]


class GroundedMaterialStrainReadout(nn.Module):
    """Select a trained strain response using actual table and jaw gaps."""

    def __init__(self, ordinary, grounded):
        super().__init__()
        self.ordinary = ordinary
        self.grounded = grounded

    def forward(self, shape, velocity, center, jaw_x, jaw_q, jaw_v, geometry, topology, *, contact=None, dt=DT):
        if contact is None:
            contact = local_frame(jaw_x), *surface_gaps(shape + center[:, None], jaw_x, jaw_q, geometry)
        _, jaws, floor = contact
        on_table = floor.amin(-1) <= .00035
        before_pinch = jaws.amin(-1).amax(-1) > 0.
        use_grounded = on_table & before_pinch
        fields = shape, velocity, center, jaw_x, jaw_q, jaw_v, geometry, topology
        if len(shape) == 1:
            readout = self.grounded if bool(use_grounded[0]) else self.ordinary
            return readout(*fields, contact=contact, dt=dt)
        ordinary = self.ordinary(*fields, contact=contact, dt=dt)
        grounded = self.grounded(*fields, contact=contact, dt=dt)
        return tuple(torch.where(use_grounded[:, None, None], a, b) for a, b in zip(grounded, ordinary, strict=True))
