"""Tie low-speed rigid transport to the actual compressed grasp pads."""

from functools import wraps

import torch

from . import math3d as so3
from .actuated_response import actuated_nodes
from .data import State
from .inertial_motion_readout import limit_vector


def finish_rigid_grasp_transport(project):
    @wraps(project)
    def finish(scene, start, proposal, rates, contacts, owner, dt, **kwargs):
        posed, updated = project(scene, start, proposal, rates, contacts, owner, dt, **kwargs)
        if (posed is proposal or len(posed.x) != 1
                or not scene.metadata.get('rigid_grasp_tangent_consistency_active', False)):
            return posed, updated
        pairs = contacts.owners
        slot = (pairs[:, 1] == owner).long()
        rows = torch.arange(len(pairs), device=pairs.device)
        driver = pairs[rows, 1 - slot]
        _, _, _, old_points, old_depth = contacts.geometry(scene, start)
        _, _, _, new_points, new_depth = contacts.geometry(scene, posed)
        compression = old_depth.minimum(new_depth) - contacts.physical_margin
        touching = (pairs == owner).any(-1) & (contacts.material > 0.) & (compression[0] > 0.)
        driven = actuated_nodes(scene)[driver]
        loaded = touching & driven
        if not bool(loaded.any()) or bool((touching & ~driven).any()):
            return posed, updated

        outward = contacts.normal * (2 * slot[:, None] - 1)
        friction = compression[0].clamp_min(0.) * contacts.material * contacts.mu * loaded
        strongest = friction.argmax()
        axis = outward[strongest]
        alignment = outward @ axis
        same = driver == driver[strongest]
        patch = torch.stack((same & (alignment > .85), ~same & (alignment < -.85)))
        weights = patch * friction
        capacity = weights.sum(-1)
        if not bool((capacity > 0.).all()):
            return posed, updated
        weights = weights / capacity[:, None]
        point_speed = (new_points - old_points)[0] / dt
        pad = point_speed[rows, 1 - slot]
        hand = weights @ pad
        if not bool((hand.norm(dim=-1) < .025).all() & ((hand[0] - hand[1]).norm() < .009)):
            return posed, updated

        def tangent(vector):
            return vector - (vector @ axis)[..., None] * axis

        slip = tangent((posed.x[0, owner] - start.x[0, owner]) / dt - hand.mean(0))
        if not bool((slip.norm() >= 1e-5) & (slip.norm() <= .03)):
            return posed, updated
        surface_slip = tangent((weights @ (point_speed[rows, slot] - pad)).mean(0))
        if bool(slip @ surface_slip < 0.):
            return posed, updated

        move_used = (posed.x[0, owner] - proposal.x[0, owner]).norm() / dt
        turn = so3.log(so3.multiply(posed.q[0, owner], so3.conjugate(proposal.q[0, owner]))) / dt
        rotation = so3.matrix(posed.q[0, owner])
        momentum = rotation @ scene.inertia[owner] @ rotation.T @ turn
        lever = new_points[0, rows, slot] - posed.x[0, owner]
        radius = (weights * lever.norm(dim=-1)).sum(-1).amin().clamp_min(1e-6)
        spin_used = momentum.norm() / (scene.mass[owner] * radius)
        budget = (2. * dt * capacity.amin() / scene.mass[owner] - move_used - spin_used).clamp_min(0.)
        correction = limit_vector(-slip, budget)
        if not bool(correction.norm() > 1e-5):
            return posed, updated
        ids = pairs.new_tensor([owner])
        x = posed.x.index_add(1, ids, (dt * correction)[None, None])
        candidate = State(x, posed.q, posed.v, posed.omega, posed.history)
        depth = contacts.geometry(scene, candidate)[-1]
        retained = ((depth[0] - contacts.physical_margin > 0.) & (weights > 0.)).any(-1)
        if not bool(retained.all() & scene.geometry_oracle.motion(start, candidate)[0].all()):
            return posed, updated
        key = 'rigid_grasp_tangent_consistency_steps'
        scene.metadata[key] = 1 + scene.metadata.get(key, 0)
        applied = torch.nn.functional.pad(correction[None, None], (0, 3))
        return candidate, updated.index_add(1, ids, applied)

    return finish
