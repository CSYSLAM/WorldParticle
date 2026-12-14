import os
def _fp16_neural_enabled(): return os.environ.get('WP_VBD_FP16_NEURAL', '0') != '0'
"""Learn the tangential impulse left over after the shared rigid proposal."""
import torch
from torch import nn

from .data import State


class RigidSupportReadout(nn.Module):
    inputs = 9

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(self.inputs, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, 2.)

    def forward(self, features):
        if _fp16_neural_enabled() and features.is_cuda:
            with torch.amp.autocast('cuda', dtype=torch.float16):
                return self._forward_impl(features).to(features.dtype)
        return self._forward_impl(features)

    def _forward_impl(self, features):
        return self.head(features).squeeze(-1).sigmoid()


def install(scene, path, device):
    import hashlib
    from pathlib import Path

    saved = torch.load(path, weights_only=True, map_location='cpu')
    if saved.get('schema') != 'rigid_support_readout_v1':
        raise ValueError('Invalid learned rigid support checkpoint')
    readout = RigidSupportReadout().to(device).eval()
    readout.load_state_dict(saved['model'], strict=True)
    scene.mixed_rigid_support_readout = readout
    with Path(path).open('rb') as stream:
        scene.metadata['rigid_support_checkpoint_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()


def support_features(scene, start, state, contacts, packet, dt, *, learned_inputs=True, angular_support=False):
    """Assemble broad fixed support, friction budget and causal slip features."""
    gravity = scene.gravity
    gravity_size = gravity.norm()
    up = -gravity / gravity_size.clamp_min(1e-20)
    moving = scene.movable[contacts.owners]
    mobile_slot = moving[:, 1].long()
    owners = contacts.owners.gather(1, mobile_slot[:, None]).squeeze(1)
    fixed = contacts.owners.gather(1, (1 - mobile_slot)[:, None]).squeeze(1)
    rows = torch.arange(len(owners), device=owners.device)
    point = packet['surface'][:, rows, mobile_slot]
    lever = point - state.x[:, owners]
    outward = contacts.normal * (2 * mobile_slot[:, None] - 1)
    point_rate = state.v[:, owners] + torch.linalg.cross(state.omega[:, owners], lever)
    normal_rate = (point_rate * outward).sum(-1)
    loaded = ((packet['start_depth'] > 0.) & packet['active'] &
              (packet['normal_load'] > 0.) & (normal_rate.abs() <= 4 * gravity_size * dt))
    stationary = ((state.v[:, fixed] == 0.).all(-1) & (state.omega[:, fixed] == 0.).all(-1)
                  & (contacts.surface_velocity == 0.).all(-1))
    support = loaded & stationary & (moving.sum(-1) == 1) & ((outward @ up) > .95)
    axis = torch.nn.functional.one_hot(up.abs().argmin(), 3).to(up)
    horizontal = torch.linalg.cross(up, axis)
    horizontal = horizontal / horizontal.norm().clamp_min(1e-20)
    first, second = lever @ horizontal, lever @ torch.linalg.cross(up, horizontal)
    impulse = packet['normal_load'] * contacts.mu * dt
    values = torch.stack((torch.ones_like(first), first, second, first.square(),
                          first * second, second.square(), impulse), -1)
    sums = state.x.new_zeros(len(state.x), scene.n, 7).index_add(1, owners, values * support[..., None])
    count, a, b, xx, xy, yy, maximum = sums.unbind(-1)
    divisor = count.clamp_min(1.)
    a, b = a / divisor, b / divisor
    xx, xy, yy = xx / divisor - a.square(), xy / divisor - a * b, yy / divisor - b.square()
    determinant = xx * yy - xy.square()
    extent = (xx + yy).clamp_min(0.)
    # Retain the geometric distinction between an area and a pivot.
    patch = (count >= 3) & (determinant > .002 * (xx + yy).square())
    budget = maximum / scene.mass.clamp_min(1e-20) * patch
    tangent = state.v - (state.v * up).sum(-1, keepdim=True) * up
    if not learned_inputs:
        return tangent, budget, None

    incoming = start.v - (start.v * up).sum(-1, keepdim=True) * up
    unit = (gravity_size * dt).clamp_min(1e-12)
    speed = tangent.norm(dim=-1)
    approach_delta = ((tangent - incoming) * tangent).sum(-1) / speed.clamp_min(1e-12)
    features = torch.stack((torch.log1p(count), torch.log1p(budget / unit),
        torch.log1p(speed / unit), torch.log1p(incoming.norm(dim=-1) / unit),
        (approach_delta / unit).clamp(-8., 8.),
        torch.log1p(state.omega.norm(dim=-1) * scene.body_radius / unit),
        (determinant / extent.square().clamp_min(1e-20)).clamp(0., .25),
        (extent.sqrt() / scene.body_radius.clamp_min(1e-12)).clamp(0., 2.),
        speed.new_full(speed.shape, 300 * dt)), -1).float()
    if angular_support:
        return tangent, budget, features, .5 * extent.sqrt()
    return tangent, budget, features


def apply(scene, start, state, contacts, packet, dt, head=None):
    from dataclasses import replace as _dc_replace
    from .rigid_step_graph import _enabled, replay_padded
    n_c = len(contacts.owners)
    pk_keys = tuple(sorted(k for k, v in packet.items() if isinstance(v, torch.Tensor)))
    if (n_c and _enabled(scene, start.x, state.x, contacts.owners, *(packet[k] for k in pk_keys))):
        fixed = (start.x, start.q, start.v, start.omega, state.x, state.q, state.v, state.omega)
        cont = (
            contacts.owners, contacts.normal, contacts.points, contacts.offsets,
            contacts.mu, contacts.surface_velocity,
            *(packet[k] for k in pk_keys),
        )
        c_dims = (0, 0, 0, 0, 0, 0) + tuple(1 for _ in pk_keys)
        def _fn(*args):
            sx, sq, sv, sw, tx, tq, tv, tw = args[:8]
            ow, nm, pt, of, mu, svel = args[8:14]
            pk = {k: v for k, v in zip(pk_keys, args[14:])}
            ct = _dc_replace(contacts, owners=ow, normal=nm, points=pt, offsets=of,
                             mu=mu, surface_velocity=svel)
            out, cnt = _apply_eager(scene, State(sx, sq, sv, sw), State(tx, tq, tv, tw), ct, pk, dt, head=head)
            return (out.x, out.q, out.v, out.omega, cnt)
        ox, oq, ov, ow, cnt = replay_padded(
            'support_apply', (id(scene), id(head), float(dt), pk_keys),
            n_c, fixed, cont, c_dims, (None, None, None, None, None), _fn)
        return State(ox, oq, ov, ow, state.history), int(cnt)
    out, cnt = _apply_eager(scene, start, state, contacts, packet, dt, head=head)
    return out, (cnt if torch.cuda.is_current_stream_capturing() else int(cnt))


def _apply_eager(scene, start, state, contacts, packet, dt, head=None):
    if not len(contacts.owners):
        return state, 0
    tangent, budget, features = support_features(scene, start, state, contacts, packet, dt,
                                                learned_inputs=head is not None)
    if head is not None:
        budget = budget * head(features).to(budget)
    fraction = (budget / tangent.norm(dim=-1).clamp_min(1e-20)).clamp(0., 1.)
    result = State(state.x, state.q, state.v - fraction[..., None] * tangent, state.omega, state.history)
    return result, (fraction > 0).sum()


def correct_endpoint(scene, start, endpoint, predicted_rate, contacts, packet, dt, head, *, excluded=None):
    """Apply the established support budget to a free rigid body in a mixed scene."""
    if not len(contacts.owners):
        return endpoint, predicted_rate
    from . import math3d as so3
    from .actuated_response import actuated_nodes

    transport = (endpoint.x - start.x) / dt
    spin = so3.log(so3.multiply(endpoint.q, so3.conjugate(start.q))) / dt
    candidate = State(endpoint.x, endpoint.q, transport, spin, endpoint.history)
    angular_support = scene.metadata.get('mixed_rigid_sticking_yaw', False)
    tangent, budget, features, *patch_radius = support_features(
        scene, start, candidate, contacts, packet, dt, angular_support=angular_support)
    up = -scene.gravity / scene.gravity.norm().clamp_min(1e-20)
    rate = predicted_rate[..., :3]
    plane_rate = rate - (rate * up).sum(-1, keepdim=True) * up
    fraction = head(features).to(budget)
    if scene.metadata.get('mixed_rigid_sticking_support', False):
        speed = torch.maximum(tangent.norm(dim=-1), plane_rate.norm(dim=-1))
        can_stick = (speed <= .025) & (speed <= budget)
        fraction = torch.where(can_stick, 1., fraction)
    budget = budget * fraction * (scene.body & ~actuated_nodes(scene))
    if excluded is not None:
        budget = budget.index_fill(1, excluded.reshape(1), 0.)

    def dissipate(value):
        fraction = (budget / value.norm(dim=-1).clamp_min(1e-20)).clamp(0., 1.)
        return value * fraction[..., None]

    translation = dissipate(tangent)
    rate_change = dissipate(plane_rate)
    x = endpoint.x - dt * translation
    q = endpoint.q
    omega = predicted_rate[..., 3:]
    if angular_support:
        # Both corrections draw from the same Coulomb budget. A broad
        # stationary patch can oppose spin even when its net linear force is zero.
        remaining = (budget - torch.maximum(translation.norm(dim=-1), rate_change.norm(dim=-1))).clamp_min(0.)
        axis = so3.rotate(so3.conjugate(q), up.expand_as(spin))
        inverse = (axis * (scene.inverse_inertia @ axis[..., None])[..., 0]).sum(-1)
        yaw_budget = remaining * scene.mass * patch_radius[0] * inverse
        angle = (spin @ up).clamp(-yaw_budget, yaw_budget)
        change = (omega @ up).clamp(-yaw_budget, yaw_budget)
        q = so3.multiply(so3.exp(-dt * angle[..., None] * up), q)
        omega = omega - change[..., None] * up
    corrected = State(x, q, endpoint.v, endpoint.omega, endpoint.history)
    return corrected, torch.cat((rate - rate_change, omega), -1)


def _driven_grasp_witnesses(scene, state, margin):
    from .actuated_response import actuated_nodes

    owner = scene.metadata['rigid_grasp_contact_owner']
    contacts = scene.candidates.rigid
    pair = contacts.owners
    slot = (pair[:, 1] == owner).long()
    row = torch.arange(len(pair), device=slot.device)
    driver = pair[row, 1 - slot]
    relevant = (pair == owner).any(-1) & actuated_nodes(scene)[driver] & (contacts.material > 0.)
    if not bool(relevant.any()):
        return None
    selected = torch.where(relevant)[0]
    points, depth = contacts.geometry(scene, state)[-2:]
    separation = depth[:, selected] - contacts.physical_margin[selected]
    imminent = separation > -margin
    if not bool(imminent.any()):
        return None
    return contacts, pair, slot, driver, selected, points, separation, imminent


def needs_finer_rigid_payload_step(scene, state, dt, *, maximum_contact_travel_m=None):
    """Keep the 120 Hz cadence near driven rigid payload contact."""
    margin = scene.metadata.get('finer_rigid_payload_approach_m')
    if margin is None or dt <= 1. / 120. + 1e-12:
        return False
    witnesses = _driven_grasp_witnesses(scene, state, margin)
    if witnesses is None or maximum_contact_travel_m is None:
        return witnesses is not None
    return _unstable_rigid_grasp(witnesses, state, dt, maximum_contact_travel_m)


def needs_finer_grasp_step(scene, state, dt, *, realized_slip=None):
    """Use the finer interval while opposed rigid contacts form or slip."""
    margin = scene.metadata.get('finer_rigid_grasp_approach_m')
    fine = getattr(scene, 'finer_material_readout', None)
    if margin is None or fine is None or dt <= fine[2] + 1e-12:
        return False
    witnesses = _driven_grasp_witnesses(scene, state, margin)
    if witnesses is None:
        return False
    return _unstable_rigid_grasp(witnesses, state, dt, .5 * margin, realized_slip=realized_slip)


def _unstable_rigid_grasp(witnesses, state, dt, maximum_contact_travel_m, *, realized_slip=None):
    contacts, pair, slot, driver, selected, points, separation, imminent = witnesses
    driver = driver[selected]
    normal = contacts.normal[selected] * (2 * slot[selected, None] - 1)
    strongest = separation.argmax(-1)
    aligned = normal[strongest] @ normal.T
    same_driver = driver == driver[strongest, None]
    first = same_driver & (aligned > .65)
    second = ~same_driver & (aligned < -.65)
    loaded = separation > 0.
    bilateral = (loaded & first).any(-1) & (loaded & second).any(-1)
    lever = points[:, selected] - state.x[:, pair[selected]]
    velocity = state.v[:, pair[selected]] + torch.linalg.cross(state.omega[:, pair[selected]], lever)
    relative = velocity[:, :, 1] - velocity[:, :, 0]
    if realized_slip is not None:
        linear, angular = realized_slip
        transport = linear[:, pair[selected]] + torch.linalg.cross(angular[:, pair[selected]], lever)
        measured = transport[:, :, 1] - transport[:, :, 0]
        normal_speed = (relative * normal).sum(-1, keepdim=True)
        tangent = measured - (measured * normal).sum(-1, keepdim=True) * normal
        # Keep live normal motion during a new impact. Accepted transport
        # measures the tangential slip of an established stationary grip.
        relative = tangent + normal_speed * normal
    relative_travel = relative.norm(dim=-1) * dt
    slip = ((relative_travel > maximum_contact_travel_m) & loaded & (first | second)).any(-1)
    return bool((imminent.any(-1) & (~bilateral | slip)).any())


def project_grasp_friction(scene, start, endpoint, rates, contacts, owner, dt, *,
                           include_spin=False, include_torsion=False):
    """Remove low-speed tangential slip using opposed loaded rigid patches."""
    from .actuated_response import actuated_nodes
    from .inertial_motion_readout import limit_vector

    if not len(contacts.owners):
        return endpoint, rates
    pairs = contacts.owners
    candidates = (pairs == owner).any(-1) & actuated_nodes(scene)[pairs].any(-1) & (contacts.material > 0.)
    if not bool(candidates.any()):
        return endpoint, rates
    _, _, _, first, old_depth = contacts.geometry(scene, start)
    _, _, _, last, new_depth = contacts.geometry(scene, endpoint)
    depth = .5 * (old_depth.clamp_min(0.) + new_depth.clamp_min(0.))
    friction_force = depth * contacts.material * contacts.mu * candidates

    # Order each row as payload then opposing driver. The dominant loaded
    # witness sets the grip axis and its driver defines the first patch.
    slot = (pairs[:, 1] == owner).long()
    rows = torch.arange(len(slot), device=slot.device)
    driver = pairs[rows, 1 - slot]
    normal = contacts.normal * (2 * slot[:, None] - 1)
    strongest = friction_force.argmax(-1)
    axis = normal[strongest]
    projection = axis @ normal.T
    opposed = torch.stack(((projection > .75) & (driver == driver[strongest, None]),
                           (projection < -.75) & (driver != driver[strongest, None])), 1)
    load = friction_force[:, None] * opposed
    capacity = load.sum(-1)
    budget = 2. * dt * capacity.amin(-1, keepdim=True) / scene.mass[owner]
    if not bool((budget > 0.).any()):
        return endpoint, rates
    transport = (last - first) / dt
    hand_rate = transport[:, rows, 1 - slot]
    lever = last[:, rows, slot] - endpoint.x[:, owner, None]
    object_rate = rates[:, owner, None, :3] + torch.linalg.cross(rates[:, owner, None, 3:].expand_as(lever), lever)
    row_slip = torch.stack((transport[:, rows, slot] - hand_rate, object_rate - hand_rate), 1)
    # Opposing Coulomb cones contribute equally. Both corrections are
    # tangent to the same bilateral grip and vanish on contact release.
    weighted = load / capacity.clamp_min(1e-12)[..., None]
    slip = torch.einsum('bji,btid->btjd', weighted, row_slip).mean(2)
    slip = slip - (slip * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
    correction = limit_vector(-slip, budget[..., None])
    index = pairs.new_tensor([owner])
    x = endpoint.x.index_add(1, index, dt * correction[:, :1])
    q = endpoint.q
    delta_spin = torch.zeros_like(correction)
    if include_spin:
        from . import math3d as so3
        from .response_operator import skew

        eye = torch.eye(3, device=axis.device, dtype=axis.dtype)
        tangent = eye - axis[..., :, None] * axis[..., None, :]
        jacobian = -tangent[:, None] @ skew(lever)
        witness_weight = weighted.mean(1)
        gram = torch.einsum('br,brij,brik->bjk', witness_weight, jacobian, jacobian)
        regularization = gram.diagonal(dim1=-2, dim2=-1).sum(-1) * .02 + 1e-12
        residual = row_slip + correction[:, :, None]
        target = -torch.einsum('br,brij,btri->bjt', witness_weight, jacobian, residual)
        angular = torch.linalg.solve_ex(gram + regularization[:, None, None] * eye, target)[0].transpose(-1,-2)
        rotation = so3.matrix(endpoint.q[:, owner])
        moment = rotation @ scene.inertia[owner] @ rotation.transpose(-1,-2)
        impulse = (moment[:, None] @ angular[..., None])[..., 0]
        remaining = (budget - correction.norm(dim=-1)).clamp_min(0.)
        radius = (witness_weight * lever.norm(dim=-1)).sum(-1)
        maximum_impulse = remaining * (scene.mass[owner] * radius[:, None])
        delta_spin = angular * (maximum_impulse / impulse.norm(dim=-1).clamp_min(1e-20)).clamp_max(1.)[..., None]
        if include_torsion:
            delta_spin = delta_spin + _grasp_torsion(
                scene, start, endpoint, rates, owner, dt, driver, axis, moment, lever, depth,
                weighted, remaining, delta_spin)
        pose = so3.multiply(so3.exp(dt * delta_spin[:, 0]), q[:, owner])
        q = q.index_copy(1, index, pose[:, None])
    rates = rates.index_add(1, index, torch.cat((correction[:, 1:], delta_spin[:, 1:]), -1))
    return State(x, q, endpoint.v, endpoint.omega, endpoint.history), rates


def _grasp_torsion(scene, start, endpoint, rates, owner, dt, drivers, axis, inertia,
                   lever, compression, weight, remaining, angular_change):
    """Distribute unused Coulomb impulse across the compressed contact patch."""
    from . import math3d as so3

    lever_size = lever.norm(dim=-1)
    patch_radius = (2. * lever_size * compression).clamp_min(0.).sqrt().minimum(lever_size)
    radius = (weight * patch_radius[:, None]).sum(-1).amin(-1)
    angular_impulse = (inertia[:, None] @ angular_change[..., None])[..., 0].norm(dim=-1)
    force_radius = (weight.mean(1) * lever_size).sum(-1).clamp_min(1e-12)
    available = (remaining * scene.mass[owner] - angular_impulse / force_radius[:, None]).clamp_min(0.)
    mobility = (axis[:, None] @ inertia @ axis[..., None])[:, 0, 0].clamp_min(1e-20).reciprocal()
    cap = available * (radius * mobility)[:, None]
    body_ids = torch.cat((drivers, drivers.new_tensor([owner])))
    rotation = so3.multiply(endpoint.q[:, body_ids], so3.conjugate(start.q[:, body_ids]))
    transport = so3.log(rotation) / dt
    terminal = rates[:, body_ids, 3:]
    spins = torch.stack((transport, terminal), 1)
    carriers = torch.einsum('br,btrd->btd', weight.mean(1), spins[:, :, :-1])
    relative = ((spins[:, :, -1] + angular_change - carriers) * axis[:, None]).sum(-1)
    return (-relative).clamp(-cap, cap)[..., None] * axis[:, None]


def project_held_normal_rate(scene, start, state, contacts, owner, accepted, dt):
    """Remove unsupported normal endpoint drift within opposed jaw impulse budgets."""
    from .actuated_response import actuated_nodes

    pairs = contacts.owners
    relevant = (pairs == owner).any(-1) & actuated_nodes(scene)[pairs].any(-1) & (contacts.material > 0.)
    if not bool(relevant.any()):
        return state
    selected = torch.where(relevant)[0]
    slot = (pairs[selected, 1] == owner).long()
    driver = pairs[selected, 1 - slot]
    normal = contacts.normal[selected] * (2 * slot[:, None] - 1)
    old_points, old_depth = contacts.geometry(scene, start)[-2:]
    old_points = old_points[:, selected]
    new_points, depth = contacts.geometry(scene, state)[-2:]
    new_points = new_points[:, selected]
    pressure = (depth[:, selected] - contacts.physical_margin[selected]).clamp_min(0.)
    persistent = old_depth[:, selected] > contacts.physical_margin[selected]
    load = pressure * contacts.material[selected] * accepted[:, None] * persistent
    strongest = load.argmax(-1)
    axis = normal[strongest]
    aligned = axis @ normal.T
    same_driver = driver == driver[strongest, None]
    opposed = torch.stack(((aligned > .75) & same_driver, (aligned < -.75) & ~same_driver), 1)
    weights = load[:, None] * opposed
    force = weights.sum(-1)
    if not bool((force > 0.).all(-1).any()):
        return state
    witness = torch.arange(len(slot), device=slot.device)
    hand_rate = (new_points[:, witness, 1 - slot] - old_points[:, witness, 1 - slot]) / dt
    payload_transport = (new_points[:, witness, slot] - old_points[:, witness, slot]) / dt
    relative_transport = ((payload_transport - hand_rate) * axis[:, None]).sum(-1)
    lever = new_points[:, witness, slot] - state.x[:, owner, None]
    object_rate = state.v[:, owner, None] + torch.linalg.cross(state.omega[:, owner, None].expand_as(lever), lever)
    slip = ((object_rate - hand_rate) * axis[:, None]).sum(-1)
    mixture = weights / force.clamp_min(1e-12)[..., None]
    weighted = (mixture * slip[:, None]).sum(-1).mean(-1)
    transport = (mixture * relative_transport[:, None].abs()).sum(-1).amax(-1)
    jaw_speed = (mixture * hand_rate[:, None].norm(dim=-1)).sum(-1).amax(-1)
    settled = (transport <= .01) & (jaw_speed <= .035)
    budget = dt * force.amin(-1) * settled / scene.mass[owner]
    correction = -axis * weighted.clamp(-budget, budget)[:, None]
    velocity = state.v.index_add(1, pairs.new_tensor([owner]), correction[:, None])
    return State(state.x, state.q, velocity, state.omega, state.history)


def project_grasp_normal(scene, endpoint, rates, contacts, owner, dt, *, sweeps=1):
    """Apply local normal pressure to a free rigid payload between driven faces."""
    from . import math3d as so3
    from .actuated_response import actuated_nodes
    from .inertial_motion_readout import limit_vector

    pairs = contacts.owners
    if not len(pairs):
        return endpoint, rates
    rows = torch.arange(len(pairs), device=pairs.device)
    slot = (pairs[:, 1] == owner).long()
    driver = pairs[rows, 1 - slot]
    relevant = (pairs == owner).any(-1) & actuated_nodes(scene)[driver] & (contacts.material > 0.)
    normal = contacts.normal * (2 * slot[:, None] - 1)
    rotation = so3.matrix(endpoint.q[:, owner])
    inertia = rotation @ scene.inertia[owner] @ rotation.transpose(-1, -2)
    metric = torch.nn.functional.pad(inertia, (3, 0, 3, 0))
    metric[:, :3, :3] = torch.eye(3, device=metric.device, dtype=metric.dtype) * scene.mass[owner]
    mass_metric = metric / dt**2
    ids = pairs.new_tensor([owner])
    trial = endpoint
    total = endpoint.x.new_zeros(len(endpoint.x), 6)
    for sweep in range(sweeps):
        surface, depth = contacts.geometry(scene, trial)[-2:]
        loaded = (depth > 0.) & relevant
        if sweep == 0 and not bool(loaded.any()):
            return endpoint, rates
        lever = surface[:, rows, slot] - trial.x[:, owner, None]
        axes = normal.expand_as(lever)
        direction = torch.cat((axes, torch.linalg.cross(lever, axes)), -1)
        stiffness = contacts.material * loaded
        system = mass_metric + direction.transpose(-1, -2) @ (direction * stiffness[..., None])
        pressure = stiffness * depth.clamp_min(0.)
        rhs = (pressure[..., None] * direction).sum(-2)
        if sweep:
            # Reuse the same free proposal and momentum budget when a
            # different set of pads becomes load bearing.
            rhs = rhs - (mass_metric @ total[..., None])[..., 0]
        correction = torch.linalg.solve_ex(system, rhs[..., None])[0][..., 0]
        value = total + correction if sweep else correction
        shift = limit_vector(value[:, :3], .001)
        turn = limit_vector(value[:, 3:], .012)
        total = torch.cat((shift, turn), -1)
        x = endpoint.x.index_add(1, ids, shift[:, None])
        pose = so3.multiply(so3.exp(turn), endpoint.q[:, owner])
        q = endpoint.q.index_copy(1, ids, pose[:, None])
        trial = State(x, q, endpoint.v, endpoint.omega, endpoint.history)
    rates = rates.index_add(1, ids, total[:, None] / dt)
    return trial, rates


def install_flat_patch(scene, model, payload, newton):
    """Identify load-bearing planar faces from the payload's native primitive."""
    import numpy as np
    from . import math3d as so3

    kinds = model.shape_type.numpy()
    supported = (kinds == int(newton.GeoType.BOX)) | (kinds == int(newton.GeoType.CYLINDER))
    shape, = np.flatnonzero((model.shape_body.numpy() == payload) & supported)
    quaternion = scene.rest_x.new_tensor(model.shape_transform.numpy()[shape, 3:])
    sizes = scene.rest_x.new_tensor(model.shape_scale.numpy()[shape])
    if kinds[shape] == int(newton.GeoType.CYLINDER):
        radii = sizes[:1]
        axes = sizes.new_tensor([[0., 0., 1.]])
    else:
        radii = sizes.roll(1).minimum(sizes.roll(-1))
        axes = torch.eye(3, device=sizes.device, dtype=sizes.dtype)
    scene.passive_rigid_flat_patch = radii, so3.rotate(quaternion, axes)


def install_table_support(scene, model, payload, table, newton, allowance):
    import numpy as np
    from . import math3d as so3

    kinds = model.shape_type.numpy()
    shapes = np.flatnonzero(model.shape_body.numpy() == payload)
    if len(shapes) != 1 or kinds[table] != int(newton.GeoType.BOX):
        raise ValueError('Analytic table support requires one rigid primitive and a fixed box table')
    shape = int(shapes[0])
    cylinder = kinds[shape] == int(newton.GeoType.CYLINDER)
    if not cylinder and kinds[shape] != int(newton.GeoType.BOX):
        raise ValueError('Analytic table support requires a box or cylinder payload')
    poses = scene.rest_x.new_tensor(model.shape_transform.numpy())
    sizes = scene.rest_x.new_tensor(model.shape_scale.numpy())
    center, half = poses[table, :3], sizes[table]
    up = center.new_tensor([0., 0., 1.])
    if not torch.equal(so3.matrix(poses[table, 3:]), torch.eye(3, dtype=center.dtype, device=center.device)):
        raise ValueError('Analytic table support requires an axis-aligned table')
    owner = model.particle_count + payload
    local = poses[shape, :3] - scene.body_com[owner]
    scene.rigid_table_support = (owner, local, poses[shape, 3:], sizes[shape], cylinder,
                                 center, half, up, allowance)


def project_table_support(scene, state):
    """Separate the actual rigid bottom feature from the table top."""
    from . import math3d as so3

    owner, local, orientation, sizes, cylinder, table, half, up, allowance = scene.rigid_table_support
    body_q = state.q[:, owner]
    center = state.x[:, owner] + so3.rotate(body_q, local)
    shape = so3.multiply(body_q, orientation)
    local_down = so3.rotate(so3.conjugate(shape), -up)
    if cylinder:
        radial = torch.nn.functional.normalize(local_down[:, :2], dim=-1, eps=1e-12) * sizes[0]
        axial = local_down[:, 2:].sign() * sizes[1]
        extreme = torch.cat((radial, axial), -1)
    else:
        extreme = local_down.sign() * sizes
    bottom = center + so3.rotate(shape, extreme)
    over_table = ((bottom[:, :2] - table[:2]).abs() <= half[:2]).all(-1)
    penetration = (table[2] + half[2] - bottom[:, 2] - allowance).clamp_min(0.)
    lift = torch.where(over_table, penetration, 0.)
    valid = lift <= .25 * scene.geometry_oracle.motion_budget
    if not state.x.is_cuda and not bool((lift > 0.).any()):
        return state, valid
    delta = (torch.where(valid, lift, 0.)[:, None] * up)[:, None]
    index = torch.tensor([owner], device=state.x.device)
    x = state.x.index_add(1, index, delta)
    return State(x, state.q, state.v, state.omega, state.history), valid


def bound_free_rigid_momentum(scene, start, endpoint, rates, contacts, owner, dt, force, torque):
    """Keep a force-free payload within its local momentum envelope."""
    from . import math3d as so3
    from .inertial_motion_readout import limit_vector

    rigid, soft = contacts.rigid, contacts.soft
    payload_rows = (rigid.owners == owner).any(-1) & (rigid.material > 0.)
    depth = rigid.geometry(scene, start)[-1] - rigid.physical_margin
    soft_rows = (soft.ports.owners[:, 0] == owner) & (contacts.soft_material.stiffness > 0.)
    soft_depth = soft.geometry(start, scene.body_com, jacobian=False)[-1]
    if bool(((depth >= -.001) & payload_rows).any() | ((soft_depth >= -.001) & soft_rows).any()):
        return endpoint, rates
    gravity = scene.gravity.reshape(-1, 3)[0]
    acceleration = gravity if force is None else gravity + force[:, owner] / scene.mass[owner]
    final_rate = start.v[:, owner] + dt * acceleration
    displacement = dt * (start.v[:, owner] + .5 * dt * acceleration)
    learned_transform = endpoint.x[:, owner] - start.x[:, owner]
    # Retain the learned discretization within one local integration defect.
    allowance = .55 * dt * acceleration.norm(dim=-1, keepdim=True)
    transport = displacement + limit_vector(learned_transform - displacement, dt * allowance)
    velocity = final_rate + limit_vector(rates[:, owner, :3] - final_rate, allowance)
    rotation = so3.matrix(start.q[:, owner])
    initial_inertia = rotation @ scene.inertia[owner] @ rotation.transpose(-1, -2)
    momentum = (initial_inertia @ start.omega[:, owner, :, None])[..., 0]
    if torque is not None:
        momentum = momentum + dt * torque[:, owner]
    rotation = so3.matrix(endpoint.q[:, owner])
    inertia = rotation @ scene.inertia[owner] @ rotation.transpose(-1, -2)
    final_spin = torch.linalg.solve_ex(inertia, momentum[..., None])[0][..., 0]
    transport_spin = so3.log(so3.multiply(endpoint.q[:, owner], so3.conjugate(start.q[:, owner]))) / dt
    average_spin = .5 * (start.omega[:, owner] + final_spin)
    spin_allowance = .05 + .05 * final_spin.norm(dim=-1, keepdim=True)
    transport_spin = average_spin + limit_vector(transport_spin - average_spin, spin_allowance)
    spin = final_spin + limit_vector(rates[:, owner, 3:] - final_spin, spin_allowance)
    index = rigid.owners.new_tensor([owner])
    x = endpoint.x.index_copy(1, index, (start.x[:, owner] + transport)[:, None])
    q = endpoint.q.index_copy(1, index, so3.multiply(so3.exp(dt * transport_spin), start.q[:, owner])[:, None])
    rates = rates.index_copy(1, index, torch.cat((velocity, spin), -1)[:, None])
    return State(x, q, endpoint.v, endpoint.omega, endpoint.history), rates


def bound_shell_rebound(scene, start, endpoint, rates, contacts, owner, dt):
    """Limit upward recoil to the elastic compression at real shell witnesses."""
    from .actuated_response import actuated_nodes

    rigid = contacts.rigid
    payload_pair = (rigid.owners == owner).any(-1)
    driven_pair = actuated_nodes(scene)[rigid.owners].any(-1)
    rigid_depth = rigid.geometry(scene, start)[-1] - rigid.physical_margin
    if bool(((rigid_depth >= -.001) & payload_pair & driven_pair).any()):
        return endpoint, rates
    gravity = scene.gravity.reshape(-1, 3)[0]
    up = -gravity / gravity.norm().clamp_min(1e-20)
    soft = contacts.soft
    stiffness = contacts.soft_material.stiffness
    owner_mask = soft.ports.owners[:, 0] == owner
    near_floor = ((-soft.normal @ up) > .75) & owner_mask & (stiffness > 0.)
    if not bool(near_floor.any()):
        return endpoint, rates
    before, _, start_depth = soft.geometry(start, scene.body_com, jacobian=False)
    after, _, end_depth = soft.geometry(endpoint, scene.body_com, jacobian=False)
    # The compressed particle radius is physical. The rigid query margin
    # does not store elastic energy in the supporting fabric.
    old_compression = (start_depth - soft.shape_margin).clamp_min(0.)
    new_compression = (end_depth - soft.shape_margin).clamp_min(0.)
    filters = getattr(soft, 'mesh_force_filter', None)
    if filters is not None:
        # The native mesh filter selects the force-bearing witness when
        # several vertex, edge and face rows describe the same patch.
        before_active = filters(start, scene.body_com)
        after_active = filters(endpoint, scene.body_com)
        old_compression = old_compression * before_active
        new_compression = new_compression * after_active
        near_floor = near_floor & (before_active | after_active)
    approach = ((before[:, :, 1] - before[:, :, 0]) -
                (after[:, :, 1] - after[:, :, 0]))
    closing = (approach * soft.normal).sum(-1) > 0.
    tolerance = .0005
    proximate = ((start_depth > soft.shape_margin - tolerance) |
                 (end_depth > soft.shape_margin - tolerance))
    compressed = (old_compression > 0.) | (new_compression > 0.)
    contact = near_floor & (compressed | (proximate & closing))
    weight = stiffness * contact
    if not bool(contact.any()):
        return endpoint, rates
    direction = (-soft.normal * weight[0, :, None]).sum(0)
    direction = direction / direction.norm().clamp_min(1e-20)
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-20)
    cloth_transport = ((after[:, :, 1] - before[:, :, 1]) / dt * direction).sum(-1)
    cloth_rate = (rates[:, soft.corners.clamp_min(0), :3]
                  * soft.ports.weights[:, 1, 1:, None]).sum(-2)
    # Compression can migrate between witnesses. Only the total decrease
    # releases energy to the payload.
    compliance_energy = (stiffness * contact *
                         (old_compression.square() - new_compression.square())).sum(-1).clamp_min(0.)
    available_speed = (compliance_energy / scene.mass[owner]).sqrt()
    body_transport = ((endpoint.x[:, owner] - start.x[:, owner]) / dt) @ direction
    transport_limit = (weight * cloth_transport).sum(-1) + available_speed
    rate_limit = (weight * (cloth_rate @ direction)).sum(-1).minimum(
        (weight * cloth_transport).sum(-1)) + available_speed
    shift = (body_transport - transport_limit).clamp_min(0.)[:, None] * direction
    rate = ((rates[:, owner, :3] @ direction) - rate_limit).clamp_min(0.)[:, None] * direction
    index = rigid.owners.new_tensor([owner])
    x = endpoint.x.index_add(1, index, -dt * shift[:, None])
    rates = rates.index_add(1, index, torch.nn.functional.pad(-rate[:, None], (0, 3)))
    return State(x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history), rates


def bound_unilateral_grasp_momentum(scene, start, endpoint, rates, contacts, owner, dt, force):
    """Limit a released payload's local impulse to the remaining jaw patch."""
    from .actuated_response import actuated_nodes
    from .inertial_motion_readout import limit_vector

    rigid = contacts.rigid
    pair = rigid.owners
    index = torch.arange(len(pair), device=pair.device)
    slot = (pair[:, 1] == owner).long()
    other = pair[index, 1 - slot]
    incident = (pair == owner).any(-1) & (rigid.material > 0.)
    driven = actuated_nodes(scene)[other]
    incoming = rigid.geometry(scene, start)[-1] - rigid.physical_margin
    proposed = rigid.geometry(scene, endpoint)[-1] - rigid.physical_margin
    compression = incoming.maximum(proposed)
    loaded = incident & driven & (compression[0] >= -1e-4)
    pads = other[loaded].unique()
    if len(pads) != 1 or bool((incident & ~driven & (compression >= 0.)).any()):
        return endpoint, rates
    pad = pads[0]
    if bool((start.v[:, pad].norm(dim=-1) > .06).any()):
        return endpoint, rates
    soft = contacts.soft
    receiving = (soft.ports.owners[:, 0] == owner) & (contacts.soft_material.stiffness > 0.)
    if bool(receiving.any()):
        soft_depth = soft.geometry(endpoint, scene.body_com, jacobian=False)[-1]
        if bool((receiving & (soft_depth >= soft.shape_margin)).any()):
            return endpoint, rates
    outward = rigid.normal[loaded] * (2 * slot[loaded, None] - 1)
    dominant = outward[compression[0, loaded].argmax()]
    coherent = (outward @ dominant) > .9
    work_load = compression[:, loaded].clamp_min(0.) * rigid.material[loaded] * coherent
    if not bool(coherent.all()):
        return endpoint, rates
    acceleration = scene.gravity.reshape(-1, 3)[0].expand_as(start.v[:, owner])
    mass = scene.mass[owner]
    if force is not None:
        acceleration = acceleration + force[:, owner] / mass
    max_normal = dt * work_load.sum(-1) / mass
    max_tangent = dt * (work_load * rigid.mu[loaded]).sum(-1) / mass
    defect = .08 * dt * (acceleration @ dominant).abs()
    free_transport = start.v[:, owner] + .5 * dt * acceleration
    free_rate = start.v[:, owner] + dt * acceleration
    transport = (endpoint.x[:, owner] - start.x[:, owner]) / dt
    actual = torch.stack((transport - free_transport, rates[:, owner, :3] - free_rate), 1)
    normal = actual @ dominant
    tangent = actual - normal[..., None] * dominant
    bounded = normal.clamp(-defect[:, None], (max_normal + defect)[:, None])[..., None] * dominant
    bounded = bounded + limit_vector(tangent, max_tangent[:, None, None] + 1e-4)
    shift, rate = (bounded - actual).unbind(1)
    target = pair.new_tensor([owner])
    x = endpoint.x.index_add(1, target, dt * shift[:, None])
    rates = rates.index_add(1, target, torch.nn.functional.pad(rate[:, None], (0, 3)))
    return State(x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history), rates


def constrain_unloaded_support(scene, start, endpoint, rates, contacts, owner, dt, force, torque=None,
                               *, material_contacts=None):
    """Reject unsupported bulk acceleration while a passive body rests on a quiet surface."""
    from .actuated_response import actuated_nodes
    from .inertial_motion_readout import limit_vector

    if not len(contacts.owners):
        return endpoint, rates
    gravity = scene.gravity.reshape(-1, 3)[0]
    acceleration = gravity.norm()
    up = -gravity / acceleration.clamp_min(1e-12)
    pairs = contacts.owners
    slot = (pairs[:, 1] == owner).long()
    other = pairs[torch.arange(len(pairs), device=pairs.device), 1 - slot]
    normal = contacts.normal * (2 * slot[:, None] - 1)
    present = (pairs == owner).any(-1) & (contacts.material > 0.)
    raw_depth = contacts.geometry(scene, start)[-1]
    gap = raw_depth - contacts.physical_margin
    close = (gap >= -.002) & present
    flat_patch = getattr(scene, 'passive_rigid_flat_patch', None)
    potential_driver = close if flat_patch is None else close & (raw_depth > 0.)
    unloaded = close.any() & ~(potential_driver & actuated_nodes(scene)[other]).any()
    if material_contacts is not None:
        soft = material_contacts.soft
        owner_rows = (soft.ports.owners[:, 0] == owner) & (material_contacts.soft_material.stiffness > 0.)
        starting_depth = soft.geometry(start, scene.body_com, jacobian=False)[-1]
        proposed_depth = soft.geometry(endpoint, scene.body_com, jacobian=False)[-1]
        loaded = (starting_depth.maximum(proposed_depth) >= soft.shape_margin - .001) & owner_rows
        unloaded = unloaded & ~loaded.any()
    if not bool(unloaded):
        return endpoint, rates
    supporting = ((gap >= -.002) & present & ~scene.movable[other] & ((normal @ up) > .98)
                  & (contacts.surface_velocity == 0.).all(-1))
    slowly = start.v[:, owner].norm(dim=-1) < .025
    enough = (supporting.sum(-1) >= 3) & slowly
    if flat_patch is not None:
        from . import math3d as so3

        radii, local_axes = flat_patch
        axes = so3.rotate(start.q[:, owner, None], local_axes)
        alignment, closest = (axes @ up).abs().max(-1)
        radius = radii[closest]
        flat = alignment >= .995
        enough = enough | (supporting.any(-1) & flat & slowly)
    if not bool(enough.any()):
        return endpoint, rates

    free = start.v[:, owner] + dt * gravity
    if force is not None:
        free = free + dt * force[:, owner] / scene.mass[owner]
    normal_rate = free @ up
    available_travel = gap.masked_fill(~supporting, -torch.inf).amax(-1).clamp_max(0.)
    normal_change = (available_travel / dt - normal_rate).clamp_min(0.)
    plane = free - normal_rate[:, None] * up
    mu = torch.where(supporting, contacts.mu, 0.).amax(-1)
    available = normal_change * mu
    target = free + normal_change[:, None] * up - limit_vector(plane, available[:, None])
    transport = (endpoint.x[:, owner] - start.x[:, owner]) / dt
    # Prevent a learned kick away from a stationary contact. The local
    # geometry admission still decides if the resulting pose is admissible.
    transform = enough[:, None] * (target - transport)
    rate = enough[:, None] * (target - rates[:, owner, :3])
    index = pairs.new_tensor([owner])
    x = endpoint.x.index_add(1, index, dt * transform[:, None])
    q = endpoint.q
    angular_rate = torch.zeros_like(rate)
    if flat_patch is not None:
        rotation = so3.matrix(start.q[:, owner])
        inertia = rotation @ scene.inertia[owner] @ rotation.transpose(-1, -2)
        spin = start.omega[:, owner]
        momentum = (inertia @ spin[..., None])[..., 0]
        if torque is not None:
            momentum = momentum + dt * torque[:, owner]
        along = (momentum @ up)[:, None] * up
        impulse = scene.mass[owner] * normal_change * radius
        rest_momentum = momentum - limit_vector(momentum - along, impulse[:, None])
        rest_momentum = rest_momentum - limit_vector(along, (mu * impulse)[:, None])
        spin = torch.linalg.solve_ex(inertia, rest_momentum[..., None])[0][..., 0]
        stable = enough & flat
        angular_rate = (spin - rates[:, owner, 3:]) * stable[:, None]
        rotation = so3.multiply(so3.exp(dt * spin), start.q[:, owner])
        q = q.index_copy(1, index, torch.where(stable[:, None], rotation, q[:, owner])[:, None])
    rates = rates.index_add(1, index, torch.cat((rate, angular_rate), -1)[:, None])
    return State(x, q, endpoint.v, endpoint.omega, endpoint.history), rates


def project_ground_rates(scene, state, contacts, accepted):
    """Enforce unilateral normal rates at loaded, passive rigid ground contacts."""
    from . import math3d as so3
    from .actuated_response import actuated_nodes
    from .inertial_motion_readout import unilateral_impulse

    if not len(contacts.owners):
        return state
    mobile = scene.movable[contacts.owners]
    slot = mobile[:, 1].long()
    owner = contacts.owners.gather(1, slot[:, None]).squeeze(1)
    support = contacts.owners.gather(1, (1 - slot)[:, None]).squeeze(1)
    normal = contacts.normal * (2 * slot[:, None] - 1)
    up = -scene.gravity / scene.gravity.norm().clamp_min(1e-20)
    passive = (mobile.sum(-1) == 1) & ~actuated_nodes(scene)[owner] & (contacts.material > 0.)
    stationary = ((state.v[:, support] == 0.).all(-1) & (state.omega[:, support] == 0.).all(-1)
                  & (contacts.surface_velocity == 0.).all(-1))
    skeleton, _, depth = contacts.geometry(scene, state)[-3:]
    touching = depth >= contacts.physical_margin - .00003
    active = passive & stationary & touching & ((normal @ up) > .95) & accepted[:, None]
    selected = torch.where(active.any(0))[0]
    if not len(selected):
        return state
    points = skeleton[:, selected, slot[selected]]
    owner = owner[selected]
    n = normal[selected].expand_as(points)
    lever = points - state.x[:, owner]
    moment = torch.linalg.cross(lever, n)
    rows = torch.cat((n, moment), -1)
    rotation = so3.matrix(state.q[:, owner])
    inertia = rotation @ scene.inverse_inertia[owner] @ rotation.transpose(-1, -2)
    direction = torch.cat((n / scene.mass[owner, None].clamp_min(1e-20),
                           (inertia @ moment[..., None])[..., 0]), -1)
    rate = torch.cat((state.v[:, owner], state.omega[:, owner]), -1)
    closing = -(rows * rate).sum(-1)
    selected_active = active[:, selected]
    rows = rows * selected_active[..., None]
    direction = direction * selected_active[..., None]
    normalizer = (rows * direction).sum(-1).clamp_min(1e-20).rsqrt()
    shared = owner[:, None] == owner[None, :]
    gram = (rows @ direction.transpose(-1, -2)) * shared
    gram = gram * normalizer[..., None] * normalizer[:, None, :]
    impulse = unilateral_impulse(
        gram, closing * normalizer * selected_active,
        fused=getattr(scene, 'compiled_response_kernels', False),
    )
    change = state.x.new_zeros(*state.x.shape[:2], 6).index_add(
        1, owner, direction * (impulse * normalizer)[..., None])
    return State(state.x, state.q, state.v + change[..., :3], state.omega + change[..., 3:], state.history)

if os.environ.get('WP_VBD_TRITON_FUSE', '1') != '0':
    RigidSupportReadout._forward_impl = torch.compile(RigidSupportReadout._forward_impl, dynamic=True)
