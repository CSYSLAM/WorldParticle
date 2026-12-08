"""Conserve finite pad traction after deformable grasp geometry is accepted."""

from functools import wraps

import torch
from torch.nn import functional as F

from .data import State
from .inertial_motion_readout import limit_vector
from .material_momentum_readout import _mesh_eligibility, mean


def quiet_held_drive_bias(prepare):
    @wraps(prepare)
    def held_packet(scene, start, dt):
        packet = prepare(scene, start, dt)
        if packet is None or not scene.metadata.get('quiet_held_drive_bias_active', False):
            return packet
        armed = packet['plan']['driven'] & (packet['plan']['slot'] >= 3)
        quiet = (armed & (packet['rate'].abs() < .06) & (packet['target_rate'].abs() < 1e-6)
                 & ((packet['target'] - packet['position']).abs() < .006))
        if not bool(quiet.any()):
            return packet
        contacts = scene.candidates
        soft = contacts.soft
        jaws = scene.material_momentum_geometry['jaws']
        depth = soft.geometry(start, scene.body_com, jacobian=False)[-1] - soft.shape_margin
        loaded = (depth > 0.) & (contacts.soft_material.stiffness > 0.) & _mesh_eligibility(scene, start, soft)
        on_pads = soft.ports.owners[:, 0] == jaws[:, None]
        if not bool((loaded[:, None] & on_pads).any(-1).all()):
            return packet
        key = 'quiet_held_drive_bias_steps'
        scene.metadata[key] = scene.metadata.get(key, 0) + 1
        previous = packet.get('explicit_reaction')
        # The mask suppresses the additive learned disturbance. The
        # learned mobility and damping gains and the finite motor remain.
        return {**packet, 'explicit_reaction': quiet if previous is None else quiet | previous}

    return held_packet


def finish_soft_grasp_transport(choose, settled_motion, step):
    @wraps(settled_motion)
    def record_motion(scene, start, endpoint, contacts, geometry, floor, rate, dt, witnesses):
        shift, velocity = settled_motion(scene, start, endpoint, contacts, geometry, floor, rate, dt, witnesses)
        if scene.metadata.get('soft_grasp_tangent_consistency_active', False):
            scene._pre_acceptance_grasp_shift = shift
        return shift, velocity

    @wraps(choose)
    def finish(scene, current, start, update, **kwargs):
        proposal, accepted, scale = choose(scene, current, start, update, **kwargs)
        if not scene.metadata.get('soft_grasp_tangent_consistency_active', False):
            return proposal, accepted, scale
        spent = getattr(scene, '_pre_acceptance_grasp_shift', None)
        scene._pre_acceptance_grasp_shift = None
        if spent is None or len(proposal.x) != 1 or not bool(accepted.all()):
            return proposal, accepted, scale
        context = kwargs['context']
        physics = kwargs['physics']
        geometry = scene.material_momentum_geometry
        contacts = context.contacts
        soft = contacts.soft
        if not len(soft.normal):
            return proposal, accepted, scale

        jaws = geometry['jaws']
        count = len(geometry['weights'])
        dt = context.dt
        before, _, previous_depth = soft.geometry(start, scene.body_com, jacobian=False)
        after, _, depth = soft.geometry(proposal, scene.body_com, jacobian=False)
        pressure = (depth.minimum(previous_depth) - soft.shape_margin).clamp_min(0.)
        pressure = pressure * contacts.soft_material.stiffness
        eligible = _mesh_eligibility(scene, start, soft) & _mesh_eligibility(scene, proposal, soft)
        axis = F.normalize(start.x[0, jaws[1]] - start.x[0, jaws[0]], dim=0)
        facing = soft.normal @ axis
        side = torch.stack((facing > .75, facing < -.75))
        pads = (soft.ports.owners[:, 0] == jaws[:, None]) & side
        friction = pads * eligible[0] * pressure[0] * contacts.soft_material.friction
        capacity = friction.sum(-1)
        other = (pressure[0] > 0.) & eligible[0] & ~pads.any(0)
        if not bool((capacity > 0.).all()) or bool(other.any()):
            return proposal, accepted, scale
        weights = friction / capacity[:, None]
        pad_speed, material_speed = ((after - before)[0] / dt).unbind(1)
        carrier = weights @ pad_speed
        if not bool((carrier.norm(dim=-1) < .025).all() & ((carrier[0] - carrier[1]).norm() < .012)):
            return proposal, accepted, scale

        def tangent(value):
            return value - (value @ axis)[..., None] * axis

        draft = mean((proposal.x[:, :count] - start.x[:, :count]) / dt, geometry)[0]
        bulk_drift = tangent(draft - carrier.mean(0))
        surface_drift = tangent((weights @ (material_speed - pad_speed)).mean(0))
        if not bool((bulk_drift.norm() > 1e-5) & (bulk_drift.norm() < .03)):
            return proposal, accepted, scale
        if bool(bulk_drift @ surface_drift < 0.):
            return proposal, accepted, scale

        # Count the largest already spent per-node tangent speed, including
        # any fitted rotation. The remaining equal load on the two pads
        # bounds a common translation of the deformable component.
        used = tangent(spent).norm(dim=-1).amax() / dt
        remaining = (2. * dt * capacity.amin() / geometry['mass'].sum() - used).clamp_min(0.)
        correction = limit_vector(-bulk_drift, remaining) * dt
        if not bool(correction.norm() > 1e-7):
            return proposal, accepted, scale
        x = torch.cat((proposal.x[:, :count] + correction, proposal.x[:, count:]), dim=1)
        trial = State(x, proposal.q, proposal.v, proposal.omega, proposal.history)
        contact_depth = soft.geometry(trial, scene.body_com, jacobian=False)[-1]
        retains = (((contact_depth[0] - soft.shape_margin > 0.) & (weights > 0.)).any(-1)).all()
        bounded = (contact_depth <= depth.maximum(soft.shape_margin + .00012) + 1e-7).all()
        if bool(retains & bounded & physics.path_feasible(scene, context.material_start, trial)[0]
                & physics.valid_state(scene, trial)[0] & scene.geometry_oracle.motion(start, trial)[0].all()):
            key = 'soft_grasp_tangent_consistency_steps'
            scene.metadata[key] = scene.metadata.get(key, 0) + 1
            scene._accepted_grasp_transport = correction / dt, carrier.mean(0)
            return trial, accepted, scale
        return proposal, accepted, scale

    @wraps(step)
    def terminal_rate(model, scene, start, dt, learned, force, torque):
        carry_rate = scene.metadata.get('soft_grasp_tangent_consistency_terminal_rate', False)
        if carry_rate:
            scene._accepted_grasp_transport = None
        result, info = step(model, scene, start, dt, learned, force, torque)
        if not carry_rate or scene._accepted_grasp_transport is None or not bool(info['accepted'].all()):
            return result, info
        correction, carrier = scene._accepted_grasp_transport
        geometry = scene.material_momentum_geometry
        count = len(geometry['weights'])
        direction = F.normalize(correction, dim=0)
        relative = mean(result.v[:, :count], geometry)[0] - carrier
        rate = correction.norm().minimum((-relative @ direction).clamp_min(0.))
        if not bool(rate > 1e-7):
            return result, info
        velocity = torch.cat((result.v[:, :count] + rate * direction, result.v[:, count:]), dim=1)
        key = 'soft_grasp_tangent_consistency_rate_steps'
        scene.metadata[key] = scene.metadata.get(key, 0) + 1
        return State(result.x, result.q, velocity, result.omega, result.history), info

    return finish, record_motion, terminal_rate
