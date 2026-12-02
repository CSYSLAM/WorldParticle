"""Local normal/tangent impact readout shared by rigid and weighted material contacts."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import math3d as so3


@dataclass(frozen=True)
class ImpulseRows:
    features: torch.Tensor
    basis: torch.Tensor
    inverse_mass: torch.Tensor
    mu: torch.Tensor
    owners: torch.Tensor
    weights: torch.Tensor
    lever: torch.Tensor
    depth: torch.Tensor
    source_slots: torch.Tensor
    soft: torch.Tensor


def inverse_mass(scene):
    return torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)


def impulse_rows(scene, start, contacts, dt, *, soft_offset=0):
    """Encode only the incoming state and owned collision witnesses."""
    rigid = getattr(contacts, 'rigid', contacts)
    _, _, _, points, depth = rigid.geometry(scene, start)
    owners = F.pad(rigid.owners, (0, 2), value=-1)
    weights = depth.new_tensor([-1., 1., 0., 0.]).expand(len(owners), -1)
    lever = F.pad(points - start.x[:, rigid.owners], (0, 0, 0, 2))
    normal, ke, kd, mu = rigid.normal, rigid.material, rigid.damping, rigid.mu
    physical_margin, surface_velocity = rigid.physical_margin, rigid.surface_velocity[None]
    slots = rigid.source_slots
    soft_rows = torch.zeros_like(slots, dtype=torch.bool)
    feature_size = torch.zeros_like(mu)
    eligible = torch.ones_like(depth)
    if hasattr(contacts, 'soft'):
        soft, material = contacts.soft, contacts.soft_material
        point, _, soft_depth = soft.geometry(start, scene.body_com, jacobian=False)
        body = soft.ports.owners[:, 0]
        soft_lever = F.pad((point[:, :, 0] - start.x[:, body])[:, :, None], (0, 0, 0, 3))
        lever = torch.cat((lever, soft_lever), 1)
        owners = torch.cat((owners, soft.ports.owners))
        weights = torch.cat((weights, soft.ports.weights[:, 1] - soft.ports.weights[:, 0]))
        depth = torch.cat((depth, soft_depth), dim=1)
        normal = torch.cat((normal, soft.normal))
        ke, kd, mu = (torch.cat((a, b)) for a, b in ((ke, material.stiffness), (kd, material.damping), (mu, material.friction)))
        physical_margin = torch.cat((physical_margin, soft.shape_margin))
        # Soft surface velocity is the additional velocity of endpoint zero.
        soft_velocity = -so3.rotate(start.q[:, body], soft.body_local_velocity)
        surface_velocity = torch.cat((surface_velocity.expand(len(start.x), -1, 3), soft_velocity), 1)
        slots = torch.cat((slots, soft.source_slots + soft_offset))
        soft_rows = torch.cat((soft_rows, torch.ones_like(soft.source_slots, dtype=torch.bool)))
        feature_size = torch.cat((feature_size, soft.feature_size.to(mu)))
        soft_eligible = (torch.ones_like(soft_depth) if soft.mesh_force_filter is None else
                         soft.mesh_force_filter(start, scene.body_com).to(soft_depth))
        eligible = torch.cat((eligible, soft_eligible), 1)

    ids = owners.clamp_min(0)
    mass_inverse = inverse_mass(scene)
    inv_m = mass_inverse[ids]
    velocity = start.v[:, ids] + torch.linalg.cross(start.omega[:, ids], lever)
    relative = (velocity * weights[None, ..., None]).sum(-2) + surface_velocity
    # Consistent orientation for local tangent components, also at zero slip.
    axis = F.one_hot(normal.abs().argmin(-1), 3).to(normal)
    first = F.normalize(torch.linalg.cross(normal, axis), dim=-1)
    second = torch.linalg.cross(normal, first)
    basis = torch.stack((normal, first, second), -1)
    local_velocity = torch.einsum('bri,rij->brj', relative, basis)
    local_gravity = scene.gravity.reshape(-1, 3)[0] @ basis
    gravity_weight = (weights * scene.movable[ids]).sum(-1)
    gravity = dt * local_gravity * gravity_weight[:, None]

    torque = torch.linalg.cross(lever, normal[None, :, None])
    local_torque = so3.rotate(so3.conjugate(start.q[:, ids]), torque)
    angular = (local_torque * (scene.inverse_inertia[ids] @ local_torque[..., None])[..., 0]).sum(-1)
    mobility = ((inv_m + angular * scene.movable[ids]) * weights.square()).sum(-1).clamp_min(1e-20)
    load_count = depth.new_zeros(len(start.x), scene.n).index_add(
        1, ids.flatten(), ((depth > 0.)[..., None] * weights.abs()).flatten(1))
    degree = (load_count[:, ids] * weights.abs()).sum(-1)
    pair = (inv_m * weights.square())
    fraction = pair[:, 1:].sum(-1)
    fraction = fraction / pair.sum(-1).clamp_min(1e-20)
    per_row = torch.stack((physical_margin * 1000., mu, soft_rows.to(mu), fraction, feature_size / 3.), -1)
    features = torch.cat((torch.asinh(depth[..., None] * 1000.),
                          torch.asinh(local_velocity * 10.),
                          gravity.expand(len(start.x), -1, -1) * 100.,
                          torch.stack((torch.log1p(ke * dt**2 * mobility),
                                       torch.log1p(kd * dt * mobility),
                                       degree.log1p(), torch.full_like(depth, 120 * dt)), -1),
                          per_row.expand(len(start.x), -1, -1), eligible[..., None]), -1)
    return ImpulseRows(features, basis, mobility, mu, ids, weights, lever, depth, slots, soft_rows)


class ContactImpulse(nn.Module):
    """Predict the endpoint-one impulse in local relative-velocity units."""
    def __init__(self):
        super().__init__()
        self.response = nn.Sequential(nn.Linear(17, 64), nn.SiLU(), nn.Linear(64, 64),
                                      nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self, features, mu):
        raw = self.response(features.to(self.response[0].weight).clamp(-18., 18.)).to(features)
        prior = local_seed(features, mu)
        normal = prior[..., :1] * (1. + .85 * raw[..., :1].tanh())
        emerging = (F.softplus(raw[..., :1] - 1.) - F.softplus(raw.new_tensor(-1.))).clamp_min(0.)
        normal = normal + .1 * emerging
        seed_tangent = prior[..., 1:] / (mu[..., None] * prior[..., :1]).clamp_min(1e-9)
        tangent = seed_tangent + raw[..., 1:].tanh()
        tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1.)
        return torch.cat((normal, normal * mu[..., None] * tangent), -1)


def local_seed(features, mu):
    """Single local compliance estimate, with no assembly or iteration."""
    dt = features[..., 10] / 120.
    depth = features[..., 0].sinh() * .001
    velocity = features[..., 1:4].sinh() * .1 + features[..., 4:7] * .01
    stiffness, damping = features[..., 7].expm1(), features[..., 8].expm1()
    travel = depth / dt - velocity[..., 0]
    numerator = stiffness * travel - damping * velocity[..., 0]
    normal = (numerator / (1. + stiffness + damping)).clamp_min(0.) * (travel > 0.)
    tangent = -velocity[..., 1:]
    strength = mu * normal
    tangent = tangent * (strength / tangent.norm(dim=-1).clamp_min(1e-12)).clamp_max(1.)[..., None]
    return torch.cat((normal[..., None], tangent), -1)


def world_impulse(rows, local):
    return torch.einsum('rij,brj->bri', rows.basis, local / rows.inverse_mass[..., None])


def owner_impulse(scene, state, rows, local):
    """Accumulate opposite linear and angular impulses on the real owners."""
    impulse = world_impulse(rows, local)
    transfer = impulse[:, :, None] * rows.weights[None, ..., None]
    # Move both endpoint wrenches to the midpoint along the segment between
    # the witness points. This avoids an unphysical couple from tangent
    # impulses on distinct (penetrating or padded) surface positions.
    separation = (rows.weights[None, ..., None] * (state.x[:, rows.owners] + rows.lever)).sum(-2)
    transport = -.5 * rows.weights.sign()
    # The particle-side affine force already acts at its material point.
    # Transport the soft pair's body reaction all the way to that point.
    transport[:, 0] += .5 * rows.soft
    anchor = rows.lever + transport[None, ..., None] * separation[..., None, :]
    torque = torch.linalg.cross(anchor, transfer) * scene.body[rows.owners][None, ..., None]
    ids = rows.owners.flatten()
    delta_p = torch.zeros_like(state.v).index_add(1, ids, transfer.flatten(1, 2))
    delta_l = torch.zeros_like(state.omega).index_add(1, ids, torque.flatten(1, 2))
    return delta_p, delta_l


def velocity_increment(scene, state, rows, local):
    delta_p, delta_l = owner_impulse(scene, state, rows, local)
    angular = (scene.inverse_inertia @ so3.rotate(so3.conjugate(state.q), delta_l)[..., None])[..., 0]
    return delta_p * inverse_mass(scene)[None, :, None], so3.rotate(state.q, angular) * scene.movable[None, :, None]


def soft_seed_residual(scene, state, contacts, head):
    """Read force-valued features on the native teacher's contact timescale."""
    label_dt = 1. / 600.
    rows = impulse_rows(scene, state, contacts, label_dt)
    features = rows.features
    local = head(features, rows.mu)
    velocity = features[..., 1].sinh() * .1
    active = rows.soft & (rows.depth + label_dt * (-velocity).clamp_min(0.) >= 0.)
    impulse = local * active[..., None]
    return -torch.cat(owner_impulse(scene, state, rows, impulse), -1) * scene.dof / label_dt


def moving_tangent_residual(scene, state, contacts, head, evaluated):
    """Change finger tangential features while retaining existing normal support."""
    label_dt = 1. / 600.
    rows = impulse_rows(scene, state, contacts, label_dt)
    local = head(rows.features, rows.mu)
    local = torch.cat((torch.zeros_like(local[..., :1]), local[..., 1:]), dim=-1)
    force = world_impulse(rows, local)[:, contacts.rigid_count:] / label_dt
    maximum = evaluated['normal_load'] * contacts.soft_material.friction
    force = force * (maximum / force.norm(dim=-1).clamp_min(1e-12)).clamp_max(1.)[..., None]
    moving = scene.movable[contacts.soft.ports.owners[:, 0]]
    active = evaluated['active'] & moving
    delta = .25 * (force - evaluated['tangent_force']) * active[..., None]
    return -contacts.soft.ports.pullback(evaluated['jacobian'], torch.stack((-delta, delta), dim=2)) * scene.dof
