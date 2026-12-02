"""Bounded learned normal and tangent corrections for a moving material port."""

import torch
from torch import nn
from torch.nn import functional as F

from . import math3d as so3
from .contact_port_supervision import kinematics
from .data import State
from .inertial_motion_readout import limit_vector


class ContactPortReadout(nn.Module):
    def __init__(self, width, *, support_seed=False):
        super().__init__()
        self.support_seed = support_seed
        self.embed = nn.Linear(width, 24, bias=False)
        self.response = nn.Sequential(nn.Linear(63, 64), nn.SiLU(), nn.Linear(64, 5))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self, start, endpoint, latent, movable, packet, dt):
        """Return material-node position and endpoint velocity increments."""
        owners, corners = packet['owners'], packet['corners']
        weights = packet['weights']
        normal = packet['normal_local']
        axis = F.one_hot(normal.abs().argmin(-1), 3).to(normal)
        first = F.normalize(torch.linalg.cross(normal, axis), dim=-1)
        second = torch.linalg.cross(normal, first)

        def tangent_components(value):
            return torch.stack(((value * first).sum(-1), (value * second).sum(-1)), -1)

        q = endpoint.q[:, owners]
        live_weight = weights * movable[corners]
        squared_weights = weights.new_zeros(start.x.shape[1]).index_add(
            0, corners.flatten(), live_weight.square().flatten()).clamp_min(.25)[None, :, None]

        def scatter(local, bound):
            rows = so3.rotate(q, local)
            x = torch.zeros_like(start.x).index_add(
                1, corners.flatten(), (rows[:, :, None] * live_weight[None, :, :, None]).flatten(1, 2))
            return limit_vector(x / squared_weights, bound)

        g0, s0, u0 = kinematics(start, packet)
        g1, s1, u1 = kinematics(endpoint, packet)
        span = min(1.25, 120 * dt)
        if self.support_seed:
            # A single local projection initializes the learned readout on
            # already compressed ports. Frictionless rows yield no tangent
            # shift, and opening rows gain no unconstrained adhesion.
            compression = (packet['margin'] - g0).clamp_min(0.)
            normal_shift = (g1 - g0 - .0001).clamp(0., .0008 * span) * (compression > 0)
            travel = u1 - u0
            distance = travel.norm(dim=-1)
            tangent_shift = (distance - .0003 * span).clamp(0., .0008 * span)
            tangent_shift = torch.minimum(tangent_shift, packet['friction'] * compression)
            local = -normal_shift[..., None] * normal - travel * (tangent_shift / distance.clamp_min(1e-12))[..., None]
            support = scatter(local, .001 * span)
            endpoint = State(endpoint.x + support, endpoint.q, endpoint.v, endpoint.omega)
            g1, s1, u1 = kinematics(endpoint, packet)
        body = self.embed(latent[:, owners])
        material = self.embed((latent[:, corners] * weights.to(latent)[None, :, :, None]).sum(-2))
        compliance = torch.stack((torch.log1p(packet['stiffness'] * dt * dt),
                                  torch.log1p(packet['damping'] * dt),
                                  packet['friction']), -1)
        condition = torch.cat((g0[..., None] * 1000, g1[..., None] * 1000,
                               tangent_components(s0) * 10, tangent_components(s1) * 10,
                               tangent_components(u1 - u0) * 1000, normal[None],
                               compliance[None], torch.full_like(g0[..., None], 120 * dt)), -1)
        value = self.response(torch.cat((body, material, condition.to(body).clamp(-20., 20.)), -1))
        values = value.tanh().to(g0)
        friction = (packet['friction'] > 0).to(g0)[None, :, None]
        tangent_x = (values[..., 1:2] * first + values[..., 2:3] * second) * friction
        local_x = (values[..., :1] * normal + tangent_x) * .0012 * span
        local_v = (values[..., 3:4] * first + values[..., 4:5] * second) * friction * .12
        shift = scatter(local_x, .0012 * span)
        if self.support_seed:
            shift = limit_vector(shift + support, .0016 * span)
        return shift, scatter(local_v, .12)
