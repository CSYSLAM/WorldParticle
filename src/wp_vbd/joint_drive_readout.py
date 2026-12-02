"""Shared latent readout for scalar driven joints on anchored trees."""

import torch
from torch import nn

from . import math3d as so3
from .data import State


def tree_plan(scene):
    if hasattr(scene, '_direct_drive_tree'):
        return scene._direct_drive_tree
    scene._direct_drive_tree = None
    spec = getattr(scene, 'joint_spec', None)
    if spec is None or not len(spec.owners):
        return None

    owners = spec.owners.tolist()
    mobility = scene.movable.tolist()
    axes = (spec.dof_index >= 0).tolist()
    active = (spec.enabled & ((spec.drive_k > 0) | (spec.drive_d > 0)).any(-1)).tolist()
    fixed = ((spec.angular_projector.square().sum((-1, -2)) > 2.5)
             & (spec.linear_projector.square().sum((-1, -2)) > 2.5) & spec.enabled).tolist()
    slots = [next((i for i, value in enumerate(row) if value), 0) for row in axes]
    mimic = getattr(scene, 'mimic_spec', None)
    followers = {} if mimic is None else dict(zip(map(tuple, mimic.pairs.tolist()), mimic.coefficients.tolist()))
    follower = {joint: (reference, offset, gain) for (joint, reference), (offset, gain) in followers.items()}

    # Admit full anchored components. Closed loops, passive/multi-axis joints,
    # and any free base retain their original maximal-coordinate response.
    children = {}
    counts = {}
    for i, (parent, child) in enumerate(owners):
        children.setdefault(parent, []).append(i)
        counts[child] = counts.get(child, 0) + 1
    levels = []
    for root, branches in children.items():
        if mobility[root] or root in counts:
            continue
        # Independent branches attached to the same static world do not
        # share an articulation or affect each other's eligibility.
        for branch in branches:
            depth = [[branch]]
            seen = set()
            while depth[-1] and all(i not in seen for i in depth[-1]):
                seen.update(depth[-1])
                depth.append([i for j in depth[-1] for i in children.get(owners[j][1], ())])
            if depth[-1] or not all(counts[owners[i][1]] == 1 and mobility[owners[i][1]] for i in seen):
                continue
            if not any(active[i] for i in seen):
                continue
            if not all(fixed[i] or (sum(axes[i]) == 1 and (active[i] or i in follower)) for i in seen):
                continue
            if any(reference not in seen or reference in follower or sum(axes[reference]) != 1
                   for joint, (reference, _, _) in follower.items() if joint in seen):
                continue
            for layer, indices in enumerate(depth[:-1]):
                if layer == len(levels):
                    levels.append([])
                levels[layer].extend(indices)
    if not levels:
        return None

    indices = [i for layer in levels for i in layer]
    location = {i: j for j, i in enumerate(indices)}
    mimic_sources = [follower.get(i, (i, 0., 1.)) for i in indices]
    selected = torch.tensor(indices, device=scene.device)
    slot = torch.tensor([slots[i] for i in indices], device=scene.device)
    offsets, gains = zip(*[(offset, gain) for _, offset, gain in mimic_sources])
    endpoints = spec.owners[selected].long()
    plan = dict(rows=selected, slot=slot, owners=endpoints,
                layers=tuple(len(layer) for layer in levels), com=scene.body_com[endpoints],
                frames=spec.frames[selected], linear=spec.linear_axes[selected, 0],
                angular=spec.angular_axes[selected, 0],
                rest=so3.multiply(so3.conjugate(spec.rest_parent[selected]), spec.rest_child[selected]),
                origin=spec.coordinate_offset[selected, slot],
                source=torch.tensor([location[source] for source, _, _ in mimic_sources], device=scene.device),
                offset=spec.frames.new_tensor(offsets), gain=spec.frames.new_tensor(gains),
                driven=torch.tensor([not fixed[i] and i not in follower for i in indices], device=scene.device))
    scene._direct_drive_tree = plan
    return plan


def coordinates(scene, state, previous, plan):
    pose = scene.joint_coordinates(state, previous)
    rows, slot, owners = plan['rows'], plan['slot'], plan['owners']
    position = pose.axis[:, rows, slot]
    covector = pose.axis_jacobian[:, rows, slot]
    twist = torch.cat((state.v, state.omega), -1)[:, owners]
    return position, (covector * twist).sum((-1, -2)), covector


def prepare(scene, start, dt):
    plan = tree_plan(scene)
    if plan is None:
        return None
    spec = scene.joint_spec
    rows, slot = plan['rows'], plan['slot']
    previous = start.history['joint_angle_prev']
    position, rate, covector = coordinates(scene, start, previous, plan)
    child = plan['owners'][:,1]
    q = start.q[:, child]
    rotation = so3.matrix(q)
    inverse = rotation @ scene.inverse_inertia[child] @ rotation.transpose(-1, -2)
    # Child mobility is a local scale for the prior. Latent gains adapt it
    # to the rest of the articulated tree and the current material/contact.
    spin = covector[..., 1, 3:]
    angular = (spin * (inverse @ spin[..., None])[..., 0]).sum(-1)
    linear = covector[..., 1, :3].square().sum(-1) / scene.mass[child].clamp_min(1e-9)
    mobility = (linear + angular).clamp(1e-6, 1e4)
    stiffness, damping = spec.drive_k[rows, slot], spec.drive_d[rows, slot]
    limits = spec.limit_k[rows, slot] > 0
    low = torch.where(limits, spec.lower[rows, slot], -torch.inf)
    high = torch.where(limits, spec.upper[rows, slot], torch.inf)
    target, target_rate, effort = [value[:, rows, slot] for value in scene.joint_controls]
    target = target.clamp(low, high)
    rotating = slot >= 3
    speed = torch.where(rotating, 4., .30).to(position)
    packet = dict(plan=plan, position=position, rate=rate, target=target, target_rate=target_rate,
                effort=effort, stiffness=stiffness, damping=damping, mobility=mobility,
                low=low, high=high, speed=speed)
    return condition(packet,position,rate,dt)


def condition(packet, position, rate, dt):
    """Condition the same drive on a causal generalized position and rate."""
    p=packet;speed=p['speed'];mobility=p['mobility']
    ks,ds=mobility*p['stiffness']*dt**2,mobility*p['damping']*dt
    force=mobility*p['effort']*dt
    rotating=(p['plan']['slot']>=3).expand_as(position)
    feature=torch.stack((rotating,(p['target']-position)/(speed*dt),rate/speed,
        p['target_rate']/speed,force/speed,ks.log1p(),ds.log1p(),
        mobility.log(),torch.full_like(position,180*dt)),-1).float().clamp(-20.,20.)
    return {**packet,'position':position,'rate':rate,'features':feature}


class JointDriveReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gains = nn.Sequential(nn.Linear(2*width+9, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.gains[-1].weight)
        nn.init.zeros_(self.gains[-1].bias)

    def forward(self, packet, latent, dt):
        parent, child = packet['plan']['owners'].unbind(-1)
        if latent is None:
            gains = packet['position'].new_zeros(*packet['position'].shape, 3)
        else:
            features = torch.cat((latent[:,parent], latent[:,child],packet['features'].to(latent)), -1)
            gains = self.gains(features).tanh().to(packet['position'])
        return advance(packet, gains, dt)


def advance(packet, gains, dt):
    p = packet
    mobility = p['mobility'] * torch.exp(2*gains[...,0])
    k, d = p['stiffness'], p['damping']
    damping = d + 2*(k/mobility).clamp_min(1e-16).sqrt()*torch.exp(gains[...,1])
    rate = (p['rate'] + dt*mobility*(k*(p['target']-p['position'])+d*p['target_rate']+p['effort']))
    rate = rate/(1+dt*mobility*(damping + dt*k))
    # A bounded signed disturbance gives the shared contact latent authority
    # even when speed and target error vanish under an external load.
    rate = (rate + .125*p['speed']*gains[...,2]).clamp(-p['speed'],p['speed'])
    value = (p['position']+dt*rate).clamp(p['low'],p['high'])
    plan = p['plan']
    value = torch.where(plan['driven'], value, p['position'])
    value = value[:,plan['source']]*plan['gain']+plan['offset']
    actual_rate = (value-p['position'])/dt
    impulse = dt*(k*(p['target']-value)+d*(p['target_rate']-actual_rate)+p['effort'])
    return value, actual_rate, impulse


def apply(plan, value, state, *, carrier=None):
    # Forward kinematics from commanded generalized coordinates. No Newton
    # dynamics call or assembled joint matrix is needed for the rigid chain.
    x, q = state.x, state.q
    start = 0
    local = value-plan['origin']
    for size in plan['layers']:
        s = slice(start,start+size)
        parent, child = plan['owners'][s].unbind(-1)
        frames = plan['frames'][s]
        com = plan['com'][s]
        parent_q = so3.multiply(q[:,parent],frames[:,0,3:])
        joint_q = so3.multiply(so3.exp(local[:,s,None]*plan['angular'][s]),plan['rest'][s])
        child_q = so3.normalize(so3.multiply(so3.multiply(parent_q,joint_q),so3.conjugate(frames[:,1,3:])))
        anchor = x[:,parent]+so3.rotate(q[:,parent],frames[:,0,:3]-com[:,0])
        child_x = (anchor+so3.rotate(parent_q,local[:,s,None]*plan['linear'][s])
                   -so3.rotate(child_q,frames[:,1,:3]-com[:,1]))
        x = x.index_copy(1,child,child_x)
        q = q.index_copy(1,child,child_q)
        start += size
    if carrier is not None:
        reference,accepted=carrier
        child=plan['owners'][:,1]
        # Articulated poses already accepted by the compliant solver need
        # not lie on the ideal FK chart. Transport the observed offset with
        # the chart increment so a zero increment is the accepted state.
        delta=so3.multiply(q[:,child],so3.conjugate(reference.q[:,child]))
        x=x.index_copy(1,child,x[:,child]+so3.rotate(delta,accepted.x[:,child]-reference.x[:,child]))
        q=q.index_copy(1,child,so3.normalize(so3.multiply(delta,accepted.q[:,child])))
    return State(x,q,state.v,state.omega,state.history)


def load_checkpoint(model, state_dict):
    prefixes = ('direct_response.joint_drive.', 'direct_response.contact_port_readout.',
                'direct_response.rigid_contact_readout.', 'direct_response.analytic_seed_bias')
    missing_prefixes = tuple(prefix for prefix in prefixes
                             if not any(name.startswith(prefix) for name in state_dict))
    expected = {name for name in model.state_dict() if name.startswith(missing_prefixes)}
    if expected:
        allocation = model.load_state_dict(state_dict, strict=False)
        if set(allocation.missing_keys) != expected or allocation.unexpected_keys:
            raise ValueError('Only complete new inertial readouts can be initialized')
    else:
        model.load_state_dict(state_dict, strict=True)
