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
    plan['frame_offsets'] = plan['frames'][..., :3] - plan['com']
    plan['child_frame_inverse'] = so3.conjugate(plan['frames'][:, 1, 3:])
    if scene.metadata.get('articulated_pose_graph', False):
        plan['pose_replay'] = {}
    if scene.metadata.get('articulated_pose_trace', False) and scene.rest_x.device.type == 'cpu':
        plan['pose_trace'] = {}
    pose_device = scene.rest_x.device.type
    if scene.metadata.get(f'articulated_pose_{pose_device}_kernel', False):
        plan[f'pose_{pose_device}_kernel'] = True
        plan['parent_frame_rotation'] = plan['frames'][:, 0, 3:]
    if scene.metadata.get('reactive_articulated_surface_load', False):
        descendants = [[] for _ in range(scene.n)]
        for index, joint in enumerate(indices):
            parent, child = owners[joint]
            descendants[child] = [*descendants[parent], index]
        influence = torch.zeros(len(indices), scene.n, dtype=torch.bool)
        for node, ancestors in enumerate(descendants):
            influence[ancestors, node] = True
        plan['surface_load_influence'] = influence.to(scene.device)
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
    if scene.metadata.get('use_explicit_prismatic_reaction', False):
        packet['explicit_reaction'] = (slot < 3) & plan['driven']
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
    bias = .125 * p['speed'] * gains[..., 2]
    if 'explicit_reaction' in p:
        bias = bias.masked_fill(p['explicit_reaction'], 0.)
    if 'unloaded' in p:
        bias = bias.masked_fill(p['unloaded'], 0.)
    rate = (rate + bias).clamp(-p['speed'],p['speed'])
    value = (p['position']+dt*rate).clamp(p['low'],p['high'])
    plan = p['plan']
    value = torch.where(plan['driven'], value, p['position'])
    value = value[:,plan['source']]*plan['gain']+plan['offset']
    actual_rate = (value-p['position'])/dt
    impulse = dt*(k*(p['target']-value)+d*(p['target_rate']-actual_rate)+p['effort'])
    return value, actual_rate, impulse


def contact_loaded_drives(scene, state, contacts, plan):
    """Detect contact loads on each drive's descendants in the current state."""
    depth = contacts.depth(scene, state)
    loaded = (depth > contacts.physical_margin) & (contacts.material > 0.)
    surface_filter = contacts.soft.mesh_force_filter
    if surface_filter is not None:
        first = contacts.rigid_count
        loaded[:, first:first + len(contacts.soft.shape)] &= surface_filter(state, scene.body_com)
    owners = contacts.owners.clamp_min(0)
    participation = (contacts.owners >= 0) & scene.body[owners]
    incident = depth.new_zeros(len(state.x), scene.n).index_add(
        1, owners.flatten(), (loaded[..., None] & participation).flatten(1).to(depth))
    descendants = plan['surface_load_influence'].to(depth)
    drives = ((incident > 0.).to(depth) @ descendants.T) > 0.
    # A mimic follower and its independent motor share the same load.
    sources = depth.new_zeros(drives.shape).index_add(1, plan['source'], drives.to(depth))
    return sources[:, plan['source']] > 0.


def _prismatic_load_axis(scene, state, plan):
    # The child's translational derivative is the parent-frame rotation.
    # A normal load on a slider does not require angular winding, anchor
    # positions, structural rows or angular Jacobians.
    parent = plan['owners'][:, 0]
    pose = so3.multiply(state.q[:, parent], plan['frames'][:, 0, 3:])
    inverse = so3.matrix(pose).transpose(-1, -2)
    axes = scene.joint_spec.linear_axes[plan['rows']]
    axes = axes.gather(1, plan['slot'].clamp_max(2)[:, None, None].expand(-1, 1, 3))[:, 0]
    result = torch.einsum('jd,bjdi->bji', axes, inverse)
    return result.masked_fill((plan['slot'] >= 3)[None, :, None], 0.)


def react_to_rigid_load(scene, start, endpoint, packet, value, contacts, payload, dt, *, free_value=None):
    """Keep finite prismatic drives compliant under the measured payload load."""
    plan = packet['plan']
    pair = contacts.owners
    on_payload = (pair == payload).any(-1) & (contacts.material > 0.)
    depth = contacts.geometry(scene, endpoint)[-1]
    loaded = (depth > 0.) & on_payload
    selected = torch.where(loaded.any(0))[0]
    if not len(selected):
        return value
    pair, depth = pair[selected], depth[:, selected]
    child = plan['owners'][:, 1]
    axis = _prismatic_load_axis(scene, endpoint, plan)
    # Positive normal pressure moves rigid slot 0 away from slot 1.
    signed_normal = contacts.normal[selected, None] * depth.new_tensor([-1., 1.])[None, :, None]
    projected = torch.einsum('brk,isk->bris', axis, signed_normal)
    belongs = pair[None] == child[:, None, None]
    prismatic = (plan['slot'] < 3) & plan['driven'][plan['source']]
    projected = projected * (belongs & prismatic[:, None, None])[None]
    stiffness = contacts.material[selected] * loaded[:, selected]
    return _apply_drive_contact(packet, value, projected.sum(-1), stiffness, depth, dt, free_value)


def couple_rigid_grasp(scene, start, endpoint, packet, free, carrier, contacts, payload, dt, sweeps):
    """Resolve normal contact on the free payload and its compliant finger drives together."""
    from .inertial_motion_readout import limit_vector

    plan = packet['plan']
    pairs = contacts.owners
    children = plan['owners'][:, 1]
    prismatic = (plan['slot'] < 3) & plan['driven'][plan['source']]
    slot = (pairs[:, 1] == payload).long()
    rows = torch.arange(len(pairs), device=pairs.device)
    drivers = pairs[rows, 1 - slot]
    belongs = (drivers[None] == children[:, None]) & prismatic[:, None]
    candidates = (pairs == payload).any(-1) & belongs.any(0) & (contacts.material > 0.)
    if not bool(candidates.any()):
        return endpoint, free, None
    selected = torch.where(candidates)[0]
    slot, belongs = slot[selected], belongs[:, selected]
    coordinates_used = None
    if plan.get('pose_cpu_kernel', False) and not torch.is_grad_enabled():
        # Drives without a witness have no off-diagonal terms in this
        # positive metric. Their correction stays zero throughout the solve.
        coordinates_used = plan['source'][belongs.any(-1)].unique(sorted=True)
    normals = contacts.normal[selected] * (2 * slot[:, None] - 1)
    rotation = so3.matrix(endpoint.q[:, payload])
    inertia = rotation @ scene.inertia[payload] @ rotation.transpose(-1, -2)
    force_metric = torch.nn.functional.pad(inertia, (3, 0, 3, 0)) / dt**2
    force_metric[:, :3, :3] = torch.eye(3, device=rotation.device, dtype=rotation.dtype) * scene.mass[payload] / dt**2
    drive_metric = packet['stiffness'] + packet['damping'] / dt + packet['mobility'].reciprocal() / dt**2
    if coordinates_used is not None:
        drive_metric = drive_metric[:, coordinates_used]
    dof = drive_metric.shape[-1]
    metric = torch.nn.functional.pad(force_metric, (0, dof, 0, dof))
    metric[:, 6:, 6:] = torch.diag_embed(drive_metric)
    body = pairs.new_tensor([payload])
    trial, value = endpoint, free
    change = endpoint.x.new_zeros((len(endpoint.x), 6 + dof))
    for iteration in range(sweeps):
        surface, depth = contacts.geometry(scene, trial)[-2:]
        depth = depth[:, selected]
        loaded = depth > 0.
        if iteration == 0 and not bool(loaded.any()):
            return endpoint, free, None
        arm = surface[:, selected, slot] - trial.x[:, payload, None]
        jacobian = torch.cat((normals.expand_as(arm), torch.linalg.cross(arm, normals.expand_as(arm))), -1)
        axis = _prismatic_load_axis(scene, trial, plan)
        gradient = torch.einsum('bik,rk->bir', axis, -normals) * belongs
        gradient = torch.zeros_like(gradient).index_add(1, plan['source'], gradient * plan['gain'][None, :, None])
        if coordinates_used is not None:
            gradient = gradient[:, coordinates_used]
        jacobian = torch.cat((jacobian, gradient.transpose(-1, -2)), -1)
        stiffness = contacts.material[selected] * loaded
        gram = jacobian.transpose(-1, -2) @ (stiffness[..., None] * jacobian)
        pressure = stiffness * depth.clamp_min(0.)
        rhs = (pressure[..., None] * jacobian).sum(1) - (metric @ change[..., None])[..., 0]
        change = change + torch.linalg.solve_ex(metric + gram, rhs[..., None])[0][..., 0]
        translation = limit_vector(change[:, :3], .0015)
        angular = limit_vector(change[:, 3:6], .012)
        finger_change = change[:, 6:].clamp(-.0025, .0025)
        if coordinates_used is not None:
            finger_change = torch.zeros_like(free).index_copy(1, coordinates_used, finger_change)
        finger = (free + finger_change).clamp(packet['low'], packet['high'])
        value = finger[:, plan['source']] * plan['gain'] + plan['offset']
        finger_change = finger - free
        if coordinates_used is not None:
            finger_change = finger_change[:, coordinates_used]
        change = torch.cat((translation, angular, finger_change), -1)
        trial = apply(plan, value, endpoint, carrier=carrier)
        x = trial.x.index_add(1, body, translation[:, None])
        q = so3.multiply(so3.exp(angular), trial.q[:, payload])
        trial = State(x, trial.q.index_copy(1, body, q[:, None]), trial.v, trial.omega, trial.history)
    return trial, value, change[:, :6] / dt


def react_to_surface_load(scene, start, endpoint, packet, value, contacts, dt, *, jaws=None, allowance=0.,
                          damp_closing=False):
    """Apply deformable contact loads to the driven coordinates that carry each witness."""
    plan = packet['plan']
    soft = contacts.soft
    prismatic = (plan['slot'] < 3) & plan['driven'][plan['source']]
    drivers = plan['owners'][:, 1]
    carrier = soft.ports.owners[:, 0]
    influence = plan.get('surface_load_influence')
    if jaws is not None:
        # The soft payload may open its own finite prismatic drives. Loads
        # on the table, arm and opposite grasp use their existing routes.
        influence = None
        prismatic = prismatic & torch.isin(drivers, jaws)
    if influence is None:
        belongs = (drivers[:, None] == carrier) & prismatic[:, None]
    else:
        belongs = influence[:, carrier] & plan['driven'][plan['source'], None]
    points, _, depth = soft.geometry(endpoint, scene.body_com, jacobian=False)
    if jaws is not None:
        compression = depth - soft.shape_margin
        excess = compression - allowance
        if damp_closing:
            previous = soft.geometry(start, scene.body_com, jacobian=False)[-1]
            closing = ((depth - previous) / dt).clamp_min(0.)
            material = contacts.soft_material
            compliance = material.damping / material.stiffness.clamp_min(1e-30)
            excess = excess.clamp_min(0.) + compliance * closing * (compression > 0.)
        depth = excess
    loaded = (depth > 0.) & belongs.any(0) & (contacts.soft_material.stiffness > 0.)
    if soft.mesh_force_filter is not None:
        loaded = loaded & soft.mesh_force_filter(endpoint, scene.body_com)
    selected = torch.where(loaded.any(0))[0]
    if not len(selected):
        return value

    normal = -soft.normal[selected]
    if influence is None:
        axis = _prismatic_load_axis(scene, endpoint, plan)
        direction = torch.einsum('bik,rk->bir', axis, normal)
    else:
        direction = _surface_normal_directions(plan, endpoint, points[:, selected, 0], normal)
    direction = direction * belongs[:, selected]
    stiffness = contacts.soft_material.stiffness[selected] * loaded[:, selected]
    return _apply_drive_contact(
        packet, value, direction, stiffness, depth[:, selected], dt, coupled=influence is not None)


def _surface_normal_directions(plan, endpoint, points, normal):
    parent = plan['owners'][:, 0]
    frame = plan['frames'][:, 0]
    parent_q = endpoint.q[:, parent]
    basis = so3.multiply(parent_q, frame[:, 3:])
    pivot = endpoint.x[:, parent] + so3.rotate(parent_q, frame[:, :3] - plan['com'][:, 0])
    offset = points[:, :, None] - pivot[:, None]
    linear = so3.rotate(basis, plan['linear'])
    angular = so3.rotate(basis, plan['angular'])
    rotation = torch.linalg.cross(angular[:, None].expand_as(offset), offset)
    derivative = torch.where((plan['slot'] < 3)[None, None, :, None], linear[:, None], rotation)
    return torch.einsum('brik,rk->bir', derivative, normal)


def separate_shell_and_drives(scene, trial, contacts, excess, chart, packet, carrier, dt, band,
                              *, target_clearance=1e-7, compliant=False):
    """Resolve cloth contact in particle and driven joint coordinates together."""
    from .inertial_motion_readout import limit_vector, unilateral_impulse

    soft = contacts.soft
    first = contacts.rigid_count
    gap = excess[:, first:first + len(soft.normal)]
    plan = packet['plan']
    influence = plan['surface_load_influence'][:, soft.ports.owners[:, 0]]
    influence = influence & plan['driven'][plan['source'], None]
    eligible = (gap >= -band) & (contacts.soft_material.stiffness > 0.)
    influenced = influence.any(0)
    if compliant:
        eligible = eligible & influenced
        if soft.mesh_force_filter is not None:
            eligible = eligible & soft.mesh_force_filter(trial, scene.body_com)
    if not bool(((gap > 0.) & eligible & influenced).any()):
        return trial, chart
    nearby = torch.where(eligible.any(0))[0]
    maximum_rows = 32 if compliant else 128
    if len(nearby) > maximum_rows:
        priority = gap[:, nearby].amax(0)
        if compliant:
            priority = priority * contacts.soft_material.stiffness[nearby]
        nearby = nearby[priority.topk(maximum_rows).indices]
    active = eligible[:, nearby]
    selected = nearby + first
    points = soft.geometry(trial, scene.body_com, jacobian=False)[0]
    drive = _surface_normal_directions(plan, trial, points[:, nearby, 0], -soft.normal[nearby])
    drive = drive * influence[:, nearby]
    drive = torch.zeros_like(drive).index_add(1, plan['source'], drive * plan['gain'][None, :, None])
    drive_inverse = 1. / (packet['mobility'].reciprocal() + dt * packet['damping'] + dt**2 * packet['stiffness'])
    drive_inverse = drive_inverse * plan['driven']
    owners = contacts.owners[selected].clamp_min(0)
    material = (scene.kind[owners] == 1) & scene.movable[owners]
    rows = contacts.normal_jacobian(scene, trial)[:, selected, :, :3]
    if compliant:
        drive = drive * active[:, None, :]
        rows = rows * active[..., None, None]
    gradient = drive.transpose(1, 2)
    mobility = torch.where(material, scene.mass[owners].clamp_min(1e-30).reciprocal(), 0.)
    directions = rows * mobility[..., None]
    shared = (owners[:, None, :, None] == owners[None, :, None, :]).to(rows)
    gram = torch.einsum('brik,bsjk,rsij->brs', rows, directions, shared)
    gram = gram + (gradient * drive_inverse[:, None]) @ gradient.transpose(1, 2)
    if compliant:
        stiffness = contacts.soft_material.stiffness[nearby]
        gram = gram + torch.diag_embed((dt**2 * stiffness).reciprocal())
    scale = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).rsqrt()
    target = torch.where(active, gap[:, nearby] + target_clearance, 0.)
    impulse = unilateral_impulse(gram * scale[..., None] * scale[:, None], target * scale,
                                 iterations=48, fused=trial.x.is_cuda) * scale
    drive_step = (drive * impulse[:, None]).sum(-1) * drive_inverse
    maximum = torch.where(plan['slot'] < 3, .001, .004).to(drive_step)
    joint = (chart + drive_step.clamp(-maximum, maximum)).clamp(packet['low'], packet['high'])
    joint = joint[:, plan['source']] * plan['gain'] + plan['offset']
    step = torch.zeros_like(trial.x).index_add(
        1, owners.flatten(), (directions * impulse[..., None, None]).flatten(1, 2))
    corrected = State(trial.x + limit_vector(step, .12 * scene.geometry_oracle.motion_budget),
                      trial.q, trial.v, trial.omega, trial.history)
    return apply(plan, joint, corrected, carrier=carrier), joint


def couple_shell_contact_load(scene, trial, contacts, value, packet, carrier, dt):
    """Apply the physical contact compression to both the cloth and the drives."""
    compression = contacts.depth(scene, trial) - contacts.physical_margin[None]
    return separate_shell_and_drives(
        scene, trial, contacts, compression, value, packet, carrier, dt,
        0., target_clearance=0., compliant=True)


def _apply_drive_contact(packet, value, direction, stiffness, depth, dt, free_value=None, *, coupled=False):
    plan = packet['plan']
    # A mimic finger shares the reference degree of freedom. Its force
    # enters that coordinate through the derivative of the mimic relation.
    direction = torch.zeros_like(direction).index_add(
        1, plan['source'], direction * plan['gain'][None, :, None])
    effort = (direction * (stiffness * depth.clamp_min(0.))[:, None]).sum(-1)
    drive_tangent = packet['stiffness'] + packet['damping'] / dt + packet['mobility'].reciprocal() / dt**2
    if free_value is not None:
        prismatic = (plan['slot'] < 3) & plan['driven']
        effort = effort - drive_tangent * (value - free_value) * prismatic[None]
    if coupled:
        contact_tangent = (direction * stiffness[:, None]) @ direction.transpose(-1, -2)
        shift = torch.linalg.solve_ex(
            contact_tangent + torch.diag_embed(drive_tangent), effort[..., None])[0][..., 0]
        maximum = torch.where(plan['slot'] < 3, .0025, .008).to(shift)
        shift = shift.clamp(-maximum, maximum)
    else:
        contact_tangent = (direction.square() * stiffness[:, None]).sum(-1)
        shift = (effort / (drive_tangent + contact_tangent).clamp_min(1e-12)).clamp(-.0025, .0025)
    corrected = (value + shift).clamp(packet['low'], packet['high'])
    return corrected[:, plan['source']] * plan['gain'] + plan['offset']


def _poses(plan, value, x, q, reference_x=None, reference_q=None, accepted_x=None, accepted_q=None):
    # Forward kinematics from commanded generalized coordinates. No Newton
    # dynamics call or assembled joint matrix is needed for the rigid chain.
    start = 0
    local = value-plan['origin']
    joint_q = so3.multiply(so3.exp(local[..., None] * plan['angular']), plan['rest'])
    translation = local[..., None] * plan['linear']
    offsets = plan.get('frame_offsets')
    child_frame_inverse = plan.get('child_frame_inverse')
    if offsets is None:
        offsets = plan['frames'][..., :3] - plan['com']
        child_frame_inverse = so3.conjugate(plan['frames'][:, 1, 3:])
    for size in plan['layers']:
        s = slice(start,start+size)
        parent, child = plan['owners'][s].unbind(-1)
        parent_rotation = q[:, parent]
        parent_q = so3.multiply(parent_rotation, plan['frames'][s, 0, 3:])
        child_q = so3.normalize(so3.multiply(so3.multiply(parent_q, joint_q[:, s]), child_frame_inverse[s]))
        anchor = x[:, parent] + so3.rotate(parent_rotation, offsets[s, 0])
        child_x = anchor + so3.rotate(parent_q, translation[:, s]) - so3.rotate(child_q, offsets[s, 1])
        x = x.index_copy(1,child,child_x)
        q = q.index_copy(1,child,child_q)
        start += size
    if reference_x is not None:
        child=plan['owners'][:,1]
        # Articulated poses already accepted by the compliant solver need
        # not lie on the ideal FK chart. Transport the observed offset with
        # the chart increment so a zero increment is the accepted state.
        delta=so3.multiply(q[:,child],so3.conjugate(reference_q[:,child]))
        x=x.index_copy(1,child,x[:,child]+so3.rotate(delta,accepted_x[:,child]-reference_x[:,child]))
        q=q.index_copy(1,child,so3.normalize(so3.multiply(delta,accepted_q[:,child])))
    return x, q


def apply(plan, value, state, *, carrier=None):
    args = (value, state.x, state.q)
    if carrier is not None:
        reference, accepted = carrier
        args += (reference.x, reference.q, accepted.x, accepted.q)
    cache = plan.get('pose_replay')
    trace = plan.get('pose_trace')
    if (plan.get(f'pose_{value.device.type}_kernel', False) and value.dtype == torch.float64
            and not torch.is_grad_enabled()):
        from .joint_pose_cpu import evaluate
        x, q = evaluate(plan, value, state, carrier)
    elif trace is not None and not value.is_cuda and not torch.is_grad_enabled():
        key = tuple((field.shape, field.dtype) for field in args)
        if key not in trace and len(trace) < 2:
            trace[key] = torch.jit.trace(lambda *inputs: _poses(plan, *inputs), args, check_trace=False)
        x, q = trace[key](*args) if key in trace else _poses(plan, *args)
    elif (cache is None or torch.is_grad_enabled() or not value.is_cuda or torch.cuda.is_current_stream_capturing()):
        x, q = _poses(plan, *args)
    else:
        current = torch.cuda.current_stream(value.device)
        key = (current.cuda_stream, tuple((x.shape, x.dtype) for x in args))
        entry = cache.get(key)
        if entry is None and len(cache) < 2:
            inputs = tuple(v.clone(memory_format=torch.contiguous_format) for v in args)
            stream = torch.cuda.Stream(device=value.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                _poses(plan, *inputs)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = _poses(plan, *inputs)
            entry = cache[key] = (inputs, output, graph)
        if entry is None:
            x, q = _poses(plan, *args)
        else:
            inputs, output, graph = entry
            for static, incoming in zip(inputs, args):
                static.copy_(incoming)
            graph.replay()
            x, q = (field.clone() for field in output)
    return State(x,q,state.v,state.omega,state.history)


def load_checkpoint(model, state_dict):
    prefixes = ('direct_response.joint_drive.', 'direct_response.contact_port_readout.',
                'direct_response.rigid_contact_readout.', 'direct_response.analytic_seed_bias',
                'direct_response.volumetric.')
    missing_prefixes = tuple(prefix for prefix in prefixes
                             if not any(name.startswith(prefix) for name in state_dict))
    expected = {name for name in model.state_dict() if name.startswith(missing_prefixes)}
    if expected:
        allocation = model.load_state_dict(state_dict, strict=False)
        if set(allocation.missing_keys) != expected or allocation.unexpected_keys:
            raise ValueError('Only complete new inertial readouts can be initialized')
    else:
        model.load_state_dict(state_dict, strict=True)
