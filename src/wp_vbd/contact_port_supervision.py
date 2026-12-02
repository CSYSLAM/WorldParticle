"""Offline labels on the rigid anchor and barycentric soft point of a port."""

import torch

from . import math3d as so3


def kinematics(state, packet, offset=0):
    owners = packet['owners'] + offset
    corners = packet['corners'] + offset
    weights = packet['weights'][None, :, :, None]
    q = so3.conjugate(state.q[:, owners])
    # Evaluate the same port in the moving body's frame at each endpoint.
    point = (state.x[:, corners] * weights).sum(-2)
    velocity = (state.v[:, corners] * weights).sum(-2)
    from_center = point - state.x[:, owners]
    anchor_delta = so3.rotate(q, from_center) - packet['anchor_from_com']
    normal = packet['normal_local']
    gap = (anchor_delta * normal).sum(-1) - packet['radius']
    anchor_lever = so3.rotate(state.q[:, owners], packet['anchor_from_com'][None])
    body_point_velocity = state.v[:, owners] + torch.linalg.cross(state.omega[:, owners], anchor_lever)
    relative_velocity = so3.rotate(q, velocity - body_point_velocity) - packet['surface_velocity']
    tangent = relative_velocity - (relative_velocity * normal).sum(-1, keepdim=True) * normal
    tangent_offset = anchor_delta - (anchor_delta * normal).sum(-1, keepdim=True) * normal
    return gap, tangent, tangent_offset


def observables(state, packet, offset=0):
    return kinematics(state, packet, offset)[:2]


def moving_ports(scene, start):
    contacts = scene.candidates
    soft = contacts.soft
    owner = soft.ports.owners[:, 0]
    moving = scene.movable[owner] & (contacts.soft_material.stiffness > 0)
    if not bool(moving.any()):
        return {}
    owner = owner[moving]
    packet = dict(owners=owner, corners=soft.corners[moving].clamp_min(0),
                  weights=soft.ports.weights[moving, 1, 1:],
                  anchor_from_com=soft.ports.local_points[moving, 0] - scene.body_com[owner],
                  normal_local=so3.rotate(so3.conjugate(start.q[:, owner]), soft.normal[moving][None])[0],
                  radius=soft.radius[moving], surface_velocity=soft.body_local_velocity[moving],
                  margin=soft.shape_margin[moving],
                  stiffness=contacts.soft_material.stiffness[moving],
                  damping=contacts.soft_material.damping[moving],
                  friction=contacts.soft_material.friction[moving])
    return packet


def candidate_mask(gap, packet):
    return gap[0] <= packet['margin'] + .0015


def readout_ports(scene, start):
    packet = moving_ports(scene, start)
    if not packet:
        return packet
    gap, _ = observables(start, packet)
    present = candidate_mask(gap, packet)
    return {key: value[present] for key, value in packet.items()} if bool(present.any()) else {}


def capture(scene, start, target, *, response=False):
    """Freeze the input query topology. The target is used only for labels."""
    packet = moving_ports(scene, start)
    if not packet:
        return packet
    start_gap, _ = observables(start, packet)
    target_gap, target_tangent, target_offset = kinematics(target, packet)
    causal = candidate_mask(start_gap, packet)
    near = (causal if response else (start_gap[0] <= .0015)) | (target_gap[0] <= .0015)
    if not bool(near.any()):
        return {}
    # Tangential slip is a contact label only when either endpoint is loaded
    # according to the native padding convention.
    margin = packet['margin']
    loaded = (start_gap[0] <= margin) | (target_gap[0] <= margin)
    packet = {key: value[near] for key, value in packet.items()}
    packet.update(native_gap=target_gap[0, near], native_tangent=target_tangent[0, near],
                  native_tangent_offset=target_offset[0, near], causal=causal[near],
                  sticky=loaded[near] & (packet['friction'] > 0.))
    if not all(bool(torch.isfinite(value).all()) for value in packet.values()):
        raise ValueError('Nonfinite native contact port labels')
    return packet


def loss(predicted, batch):
    from .cached_dynamics import device_values
    from .multirate_objective import robust

    errors = []
    for offset, frame in zip(batch.offsets, batch.frames):
        packet = frame.get('contact_ports')
        if not packet:
            continue
        packet = device_values(packet, predicted.x.device)
        gap, tangent = observables(predicted, packet, offset)
        gap_error = robust(gap - packet['native_gap'], .0005)
        tangent_error = robust(tangent - packet['native_tangent'], .04).mean(-1)
        sticky = packet['sticky']
        errors.append(torch.stack((gap_error.mean(),
                                   (tangent_error * sticky).sum() / sticky.sum().clamp_min(1))))
    return torch.stack(errors).mean(0) if errors else None


def response_loss(predicted, batch):
    from .cached_dynamics import device_values
    from .multirate_objective import robust

    def reduction(values):
        if not values.numel():
            return values.sum()
        return values.mean() + .2 * values.topk(max(1, len(values) // 10)).values.mean()

    errors = []
    for offset, frame in zip(batch.offsets, batch.frames):
        packet = frame.get('contact_ports')
        if not packet or not bool(packet['causal'].any()):
            continue
        usable = packet['causal']
        packet = device_values({key: value[usable] for key, value in packet.items()}, predicted.x.device)
        gap, tangent, tangent_offset = kinematics(predicted, packet, offset)
        friction = packet['sticky']
        gap = robust(gap[0] - packet['native_gap'], .0005)
        transport = robust(tangent_offset[0, friction] - packet['native_tangent_offset'][friction], .0006).mean(-1)
        slip = robust(tangent[0, friction] - packet['native_tangent'][friction], .04).mean(-1)
        errors.append(torch.stack((reduction(gap), reduction(transport), reduction(slip))))
    return torch.stack(errors).mean(0) if errors else None


def rollout_loss(head, sequences, inputs, device):
    """Propagate own-state material error through cached carrier increments.

    The local contact head sees its own preceding soft state. Drives, graph
    rows and carrier increments are fixed. The last step carries that error
    over the native endpoint without another contact correction, isolating
    the error available to a downstream step. It does not run a live solver.
    """
    from .cached_dynamics import state
    from .data import State
    from .multirate_objective import robust

    def jacobians(x, tetrahedra, inverse):
        corners = x[:, tetrahedra]
        return torch.linalg.det((corners[:, :, 1:] - corners[:, :, :1]).transpose(-1, -2) @ inverse)

    losses = []
    for sequence in sequences:
        frames = sequence['frames'][sequence['context']:]
        if len(frames) < 3 or not any(inputs[id(frame)][3] for frame in frames[:-1]):
            continue
        if any(abs(a['provenance']['time_end'] - b['provenance']['time_start']) > 1e-9
               for a,b in zip(frames,frames[1:])):
            continue
        values = frames[0]['scene']['values']
        tetrahedra = values.get('tets')
        if tetrahedra is None or not len(tetrahedra):
            continue
        tetrahedra, inverse = tetrahedra.to(device), values['tet_Dm'].to(device)
        movable = values['movable'].to(device)
        material = ((values['kind'].to(device) == 0) & movable)
        if not bool(material.any()):
            continue
        previous = None
        motion, volume = [], []
        for index, frame in enumerate(frames):
            start, carrier, latent, packet = inputs[id(frame)]
            target = state(frame['target'],device)
            dt = frame['dt']
            final = index == len(frames) - 1
            if previous is not None:
                dx = (previous.x - start.x) * material[None,:,None]
                dv = (previous.v - start.v) * material[None,:,None]
                start = State(start.x + dx,start.q,start.v + dv,start.omega)
                carrier = target if final else carrier
                carrier = State(carrier.x + dx + dt*dv,carrier.q,carrier.v + dv,carrier.omega)
            if packet and not final:
                dx, dv = head(start,carrier,latent,movable,packet,dt)
                carrier = State(carrier.x + dx,carrier.q,carrier.v + dv,carrier.omega)
            reference_ratio = jacobians(target.x,tetrahedra,inverse)
            ratio = jacobians(carrier.x,tetrahedra,inverse)
            pressure = robust((reference_ratio - ratio - .02).clamp_min(0),.04)
            local_volume = pressure.mean() + .25*pressure.topk(max(1,pressure.shape[-1]//20)).values.mean()
            if final:
                losses.append(torch.stack((torch.stack(motion).mean(),torch.stack(volume).mean(),local_volume)))
            else:
                position = robust(carrier.x[:,material] - target.x[:,material],.0015).mean()
                speed = robust(carrier.v[:,material] - target.v[:,material],.10).mean()
                motion.append(position + .25*speed)
                volume.append(local_volume)
            previous = carrier
    return torch.stack(losses).mean(0) if losses else None
