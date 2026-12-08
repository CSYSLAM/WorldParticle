"""Learn the relative motion of a rigid payload on a loaded shell patch."""

import torch
from torch import nn

from . import math3d as so3
from .data import State
from .shell_contact_stability import _box_is_held, box_sheet_gap, patch_stretch_scale


def witness_features(scene, state, dt, *, with_patch=False, with_strain=False):
    owner, _, _, half, up = scene.pinned_shell_box
    radius = 2. * scene.pinned_shell_box_allowance
    gap, probes, triangles, barycentric = box_sheet_gap(scene, state, witnesses=True)
    closest = gap.amin(-1)
    finite = torch.isfinite(closest)
    closest = torch.where(finite, closest, 4. * radius)
    supported = (gap <= 1.75 * radius) & (gap <= closest[:, None] + radius)
    weights = supported / supported.sum(-1, keepdim=True).clamp_min(1.)
    batch = torch.arange(len(state.x), device=state.x.device)[:, None, None]
    surface_rate = (state.v[batch, triangles] * barycentric[..., None]).sum(2)
    surface_rate = (surface_rate * weights[..., None]).sum(1)
    relative = state.v[:, owner] - surface_rate
    vertical = relative @ up
    tangent = relative - vertical[:, None] * up
    spin = state.omega[:, owner]

    corners = state.x[batch, triangles]
    local_normal = torch.linalg.cross(corners[:, :, 1] - corners[:, :, 0],
                                     corners[:, :, 2] - corners[:, :, 0])
    local_normal = torch.nn.functional.normalize(local_normal, dim=-1)
    local_normal = torch.where(((local_normal @ up) < 0.)[..., None], -local_normal, local_normal)
    patch_normal = (local_normal * weights[..., None]).sum(1)
    patch_normal = torch.nn.functional.normalize(patch_normal, dim=-1)
    rotation = so3.matrix(state.q[:, owner])
    facing = (up @ rotation)
    axis = facing.abs().argmax(-1)
    body_up = rotation.gather(-1, axis[:, None, None].expand(-1, 3, 1))[..., 0]
    body_up = body_up * (body_up @ up).sign()[:, None]
    tilt = torch.linalg.cross(body_up, patch_normal)
    spread = torch.where(supported, gap - closest[:, None], 0.).amax(-1)
    clock = torch.broadcast_to(torch.as_tensor(dt, dtype=closest.dtype, device=closest.device), closest.shape)
    feature = torch.stack((closest / radius, spread / radius, vertical * 10., tangent.norm(dim=-1) * 10.,
                           spin.norm(dim=-1) * half.norm() * 10., tilt.norm(dim=-1) * 5.,
                           (surface_rate @ up) * 10., clock * 120.), -1).float()
    if with_strain:
        def metric(vertices):
            first, second = (vertices[:, :, 1:] - vertices[:, :, :1]).unbind(-2)
            return first.square().sum(-1), (first * second).sum(-1), second.square().sum(-1)

        a, b, c = metric(corners)
        ar, br, cr = metric(scene.rest_x[triangles])
        rest_area = (ar * cr - br.square()).clamp_min(1e-24)
        area_ratio_squared = (a * c - b.square()).clamp_min(0.) / rest_area
        trace = (a * cr + c * ar - 2 * b * br) / rest_area
        stretch = (.5 * (trace + (trace.square() - 4 * area_ratio_squared).clamp_min(0.).sqrt()))
        stretch = stretch.clamp_min(0.).sqrt()
        maximum_stretch = torch.where(supported, (stretch - 1.).clamp_min(0.), 0.).amax(-1)
        patch_area = ((area_ratio_squared.sqrt() - 1.) * weights).sum(-1)
        feature = torch.cat((feature, torch.stack((10. * maximum_stretch, 10. * patch_area), -1).float()), -1)
    valid = (finite & (supported.sum(-1) >= 3) & (closest >= -radius)
             & (relative.norm(dim=-1) < .45) & ((patch_normal @ up) > .85))
    packet = feature, closest, surface_rate, tangent, vertical, spin, tilt, valid
    if not with_patch:
        return packet
    particle_weight = state.x.new_zeros(state.x.shape[:2]).scatter_add(
        1, triangles.flatten(1), (weights[..., None] * barycentric).flatten(1))
    return packet, particle_weight


class ShellPayloadSupport(nn.Module):
    """A small contact readout for a steady receiving patch and a dynamic payload."""

    schema = 'shell_payload_relative_motion_v1'
    coupled_schema = 'shell_payload_coupled_motion_v2'
    transport_schema = 'shell_payload_transport_v3'
    strain_schema = 'shell_payload_strain_conditioned_v4'

    def __init__(self, *, coupled=False, payload_transport=False, strain_conditioned=False):
        super().__init__()
        self.coupled = coupled or payload_transport or strain_conditioned
        self.payload_transport = payload_transport
        self.strain_conditioned = strain_conditioned
        outputs = 5 + int(self.coupled) + int(payload_transport)
        self.response = nn.Sequential(
            nn.Linear(10 if strain_conditioned else 8, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, outputs))

    @classmethod
    def from_checkpoint(cls, checkpoint):
        schema = checkpoint.get('schema')
        if schema not in (cls.schema, cls.coupled_schema, cls.transport_schema, cls.strain_schema):
            raise ValueError('Invalid learned cloth and payload support checkpoint')
        model = cls(coupled=schema == cls.coupled_schema, payload_transport=schema == cls.transport_schema,
                    strain_conditioned=schema == cls.strain_schema)
        model.load_state_dict(checkpoint['model'], strict=True)
        return model

    def forward(self, feature, gap, tangent, vertical, spin, tilt, radius):
        output = self.response(feature.clamp(-8., 8.)).tanh().to(gap)
        clock = feature[:, 7].to(gap)
        tangent_rate = tangent * torch.exp(-(1. + output[:, :1]) * clock[:, None])
        angular_rate = (spin + 2. * output[:, 1:2] * clock[:, None] * tilt)
        angular_rate = angular_rate * torch.exp(-(1. + output[:, 2:3]) * clock[:, None])
        normal_rate = vertical + .18 * output[:, 3] * clock
        next_gap = gap + .75 * radius * output[:, 4] * clock
        prediction = tangent_rate, normal_rate, angular_rate, next_gap
        if self.coupled:
            patch_transport = .35 * output[:, 5]
            prediction = (*prediction, patch_transport)
            if self.payload_transport:
                payload_transport = patch_transport + normal_rate + .12 * output[:, 6] * clock
                prediction = (*prediction, payload_transport)
        return prediction


def install_patch_transport_stencil(scene, rings=1):
    faces = scene.triangles
    edges = torch.stack((faces, faces.roll(-1, dims=1)), dim=-1).reshape(-1, 2)
    origins, neighbors = torch.cat((edges, edges.flip(-1))).unique(dim=0).unbind(-1)
    degree = torch.bincount(origins, minlength=scene.n).clamp_min(1)
    scene.patch_transport_stencil = origins, neighbors, degree, rings


def _adjust_patch(scene, start, trial, rates, weight, transport, dt, up):
    """Distribute mean normal transport in the mass metric of the loaded patch."""
    inverse = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)
    stencil = getattr(scene, 'patch_transport_stencil', None)
    if stencil is not None:
        origins, neighbors, degree, rings = stencil
        neighborhood = weight
        distribution = weight
        for ring in range(rings):
            neighborhood = torch.zeros_like(weight).index_add(1, origins, neighborhood[:, neighbors]) / degree
            distribution = distribution + (.5 ** ring) * neighborhood
        # The same mean load spreads over the material neighborhood.
        # The pinned vertices remain at zero mobility.
        residual = distribution * inverse
        mobility = (weight * residual).sum(-1, keepdim=True)
        distribution = residual / mobility.clamp_min(1e-20)
    else:
        mobility = (weight.square() * inverse).sum(-1, keepdim=True)
        distribution = weight * inverse / mobility.clamp_min(1e-20)
    proposed = (weight * ((trial.x - start.x) @ up)).sum(-1) / dt
    required = transport - proposed
    limit = .15 * scene.geometry_oracle.motion_budget
    maximum = (limit / dt) / distribution.abs().amax(-1).clamp_min(1e-20)
    correction = distribution * required.clamp(-maximum, maximum)[:, None]
    change = correction[..., None] * up
    strain_limit = scene.metadata.get('shell_payload_transport_stretch_limit')
    if strain_limit is not None:
        change = change * patch_stretch_scale(scene, trial.x, dt * change, strain_limit)
        transport = proposed + (weight * (change @ up)).sum(-1)
    elif scene.metadata.get('consistent_shell_payload_transport', False):
        # A clamped cloth correction has lower realized transport. Use
        # the achieved patch rate when advancing the supported payload.
        realized = proposed + (weight * (change @ up)).sum(-1)
        transport = torch.where(required.abs() > maximum, realized, transport)
    adjusted = State(trial.x + dt * change, trial.q, trial.v, trial.omega, trial.history)
    return adjusted, rates + torch.nn.functional.pad(change, (0, 3)), transport


def apply(head, scene, start, trial, rates, contacts, dt):
    owner, _, _, _, up = scene.pinned_shell_box
    if _box_is_held(scene, start, contacts.rigid, owner):
        return trial, rates
    packet = witness_features(scene, start, dt, with_patch=head.coupled, with_strain=head.strain_conditioned)
    if head.coupled:
        packet, patch = packet
    feature, gap, surface_rate, tangent, normal, spin, tilt, loaded = packet
    if not bool(loaded.all()):
        return trial, rates

    radius = 2. * scene.pinned_shell_box_allowance
    tangent, normal, spin, next_gap, *transport = head(feature, gap, tangent, normal, spin, tilt, radius)
    if scene.metadata.get('limit_expanding_shell_payload_gap', False):
        # An opening gap at a loaded patch must be supported by the predicted
        # separating rate. Cloth transport and decreasing gaps are independent.
        next_gap = torch.where(gap <= radius, next_gap.minimum(gap + dt * normal.clamp_min(0.)), next_gap)
    linear = surface_rate + tangent + normal[:, None] * up
    if head.coupled:
        patch_transport = transport[0]
        incoming = surface_rate @ up
        if scene.metadata.get('consistent_shell_payload_transport', False):
            # A sustained loaded patch uses the same endpoint rate range
            # for its learned displacement and the carried payload.
            outgoing = (patch * (rates[..., :3] @ up)).sum(-1)
            bounded_transport = patch_transport.clamp(incoming.minimum(outgoing), incoming.maximum(outgoing))
            patch_transport = torch.where(gap <= radius, bounded_transport, patch_transport)
        candidate, updated_rates, patch_transport = _adjust_patch(
            scene, start, trial, rates, patch, patch_transport, dt, up)
        linear = linear + (patch_transport - incoming)[:, None] * up
    else:
        candidate, updated_rates = trial, rates
    ids = scene.triangles.new_tensor([owner])
    transport_rate = linear
    if head.payload_transport:
        transport_rate = linear + (transport[1] - linear @ up)[:, None] * up
    position = start.x[:, owner] + dt * transport_rate
    orientation = so3.normalize(so3.multiply(so3.exp(dt * spin), start.q[:, owner]))
    local = State(candidate.x.index_copy(1, ids, position[:, None]),
                  candidate.q.index_copy(1, ids, orientation[:, None]), trial.v, trial.omega, trial.history)
    _, proposed_gap, _, _, _, _, _, nearby = witness_features(scene, local, dt)
    shift = next_gap - proposed_gap
    if head.payload_transport:
        shift = (-scene.pinned_shell_box_allowance - proposed_gap).clamp_min(0.)
    if not bool((nearby & (shift.abs() <= radius)).all()):
        return trial, rates
    position = position + shift[:, None] * up
    result = State(local.x.index_copy(1, ids, position[:, None]), local.q, local.v, local.omega, local.history)
    if not bool(scene.geometry_oracle.motion(start, result)[0].all()):
        return trial, rates
    return result, updated_rates.index_copy(1, ids, torch.cat((linear, spin), -1)[:, None])
