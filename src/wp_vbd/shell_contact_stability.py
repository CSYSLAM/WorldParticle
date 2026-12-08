"""Bound excessive shell edge extension before self-contact validation."""
import torch

from . import math3d as so3
from .data import State
from .inertial_motion_readout import limit_vector, local_lengths


def two_clamp_plan(scene):
    """Identify the connected prescribed edges and their rest coordinates."""
    generation = getattr(scene, 'static_geometry_generation', 0)
    cached = getattr(scene, '_boundary_acceleration_plan', None)
    if cached is None or cached[0] != generation:
        pins = scene.fixed_particle_ids
        pinned = set(pins.tolist())
        edges = scene.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        pinned_mask = torch.zeros_like(scene.movable)
        pinned_mask[pins] = True
        edges = edges[pinned_mask[edges].all(-1)].tolist()
        neighbors = {i: set() for i in pinned}
        for first, second in edges:
            neighbors[first].add(second)
            neighbors[second].add(first)
        groups = []
        while pinned:
            group = {pinned.pop()}
            stack = list(group)
            while stack:
                adjacent = neighbors[stack.pop()] & pinned
                pinned.difference_update(adjacent)
                group.update(adjacent)
                stack.extend(adjacent)
            groups.append(sorted(group))
        groups.sort()
        plan = None
        if len(groups) == 2 and min(map(len, groups)) >= 2:
            rest = scene.rest_x
            members = [pins.new_tensor(group) for group in groups]
            centers = torch.stack([rest[group].mean(0) for group in members])
            axis = centers[1] - centers[0]
            squared_length = axis.square().sum()
            if float(squared_length) > 1e-12:
                fraction = ((rest - centers[0]) @ axis / squared_length).clamp(0., 1.)
                lookup = pins.new_full((scene.n,), -1)
                lookup[pins] = torch.arange(len(pins), device=pins.device)
                directions = []
                for group, center in zip(members, centers):
                    # Pick opposite ends of the same material line to
                    # measure its actual rotation at the two sample times.
                    first = (rest[group] - center).square().sum(-1).argmax()
                    last = (rest[group] - rest[group[first]]).square().sum(-1).argmax()
                    directions.append(lookup[group[torch.stack((first, last))]])
                plan = (pins, [lookup[group] for group in members], directions, fraction)
        cached = scene._boundary_acceleration_plan = generation, plan
    return cached[1]


def boundary_acceleration_direction(scene, start, trial):
    """Build a causal acceleration direction from two rotating cloth clamps."""
    plan = two_clamp_plan(scene)
    if plan is None:
        return torch.zeros_like(start.x)

    pins, groups, directions, fraction = plan
    previous = (start.history or {}).get('pin_x_prev', start.x[:, pins])
    prescribed = trial.x[:, pins]
    basis = []
    for group, pair in zip(groups, directions):
        center = previous[:, group].mean(1, keepdim=True)
        old = previous[:, pair[1]] - previous[:, pair[0]]
        new = prescribed[:, pair[1]] - prescribed[:, pair[0]]
        old = old / old.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        new = new / new.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        relative = so3.normalize(torch.cat((torch.linalg.cross(old, new),
                                            1. + (old * new).sum(-1, keepdim=True)), -1))
        offset = start.x - center
        # The odd terms of the forward and inverse rotations cancel.
        # Evaluate their remaining second difference without subtracting
        # nearly equal positions at small angular increments.
        rotation_vector = relative[:, None, :3].expand_as(offset)
        acceleration = 4. * torch.linalg.cross(
            rotation_vector, torch.linalg.cross(rotation_vector, offset))
        basis.append(acceleration)
    result = torch.lerp(basis[0], basis[1], fraction[None, :, None])
    initialized = (start.history or {}).get('pin_initialized')
    if initialized is not None:
        result = result * initialized.reshape(-1, 1, 1)
    return result * scene.movable[None, :, None]


def follow_boundary_carrier(scene, start, trial):
    """Preserve short shell attachments under moving, prescribed edge pins."""
    pins = scene.fixed_particle_ids
    if len(pins) < 2:
        return trial
    generation = getattr(scene, 'static_geometry_generation', 0)
    rings = scene.metadata.get('shell_boundary_transition_rings', 1)
    plan = getattr(scene, '_boundary_carrier_plan', None)
    key = generation, rings
    if plan is None or plan[0] != key:
        faces = scene.triangles
        edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]))
        fixed = (~scene.movable[edges]).sum(-1)
        adjoining = edges[fixed == 1]
        if not len(adjoining):
            return trial
        free = torch.where(scene.movable[adjoining[:, 0]], adjoining[:, 0], adjoining[:, 1])
        anchor = torch.where(scene.movable[adjoining[:, 0]], adjoining[:, 1], adjoining[:, 0])
        separation = (scene.rest_x[free] - scene.rest_x[anchor]).norm(dim=-1)
        minimum = separation.new_full((scene.n,), float('inf')).scatter_reduce(0, free, separation, reduce='amin')
        ids = torch.arange(len(free), device=free.device)
        nearest = free.new_full((scene.n,), len(free)).scatter_reduce(
            0, free, torch.where(separation == minimum[free], ids, len(free)), reduce='amin')
        mobile = torch.where(nearest < len(free))[0]
        best = nearest[mobile]
        lookup = pins.new_full((scene.n,), -1)
        lookup[pins] = torch.arange(len(pins), device=pins.device)
        end = lookup[anchor[best]]
        pinned_edge = edges[fixed == 2]
        directed = torch.cat((pinned_edge, pinned_edge.flip(-1)))
        partner = pins.clone()
        if len(directed):
            length = (scene.rest_x[directed[:, 1]] - scene.rest_x[directed[:, 0]]).norm(dim=-1)
            first = lookup[directed[:, 0]]
            minimum = length.new_full((len(pins),), float('inf')).scatter_reduce(0, first, length, reduce='amin')
            order = torch.arange(len(first), device=pins.device)
            nearest = pins.new_full((len(pins),), len(first)).scatter_reduce(
                0, first, torch.where(length == minimum[first], order, len(first)), reduce='amin')
            connected = nearest < len(first)
            partner[connected] = directed[nearest[connected], 1]
        propagation = None
        if rings > 1:
            mobile_edges = edges[fixed == 0].sort(dim=1).values.unique(dim=0)
            links = torch.cat((mobile_edges, mobile_edges.flip(-1)))
            sender, receiver = links.unbind(-1)
            degree = torch.bincount(receiver, minlength=scene.n).clamp_min(1)
            propagation = sender, receiver, .65 / degree.to(scene.rest_x)
        plan = scene._boundary_carrier_plan = key, mobile, end, lookup[partner][end], separation[best], propagation
    _, mobile, anchor, neighbor, rest_length, propagation = plan
    previous = start.history['pin_x_prev']
    current = trial.x[:, pins]
    source = previous[:, neighbor] - previous[:, anchor]
    destination = current[:, neighbor] - current[:, anchor]
    unit_source = source / source.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit_destination = destination / destination.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    axis = torch.linalg.cross(unit_source, unit_destination)
    real = 1. + (unit_source * unit_destination).sum(-1, keepdim=True)
    rotation = so3.normalize(torch.cat((axis, real), -1))
    mobile_start = start.x[:, mobile]
    offset = so3.rotate(rotation, mobile_start - previous[:, anchor])
    strain_limit = scene.metadata.get('shell_edge_stretch_limit') or 1.32
    offset = limit_vector(offset, (strain_limit * rest_length)[..., None])
    carried = current[:, anchor] + offset
    proposed = trial.x[:, mobile]
    stretch = (proposed - current[:, anchor]).norm(dim=-1)
    strength = ((stretch / rest_length - 1.15) / max(strain_limit - 1.15, .05)).clamp(0., 1.)
    target = proposed + strength[..., None] * (carried - proposed)
    moved = mobile_start + limit_vector(target - mobile_start, .99 * scene.geometry_oracle.motion_budget)
    moved = torch.where((strength > 0.)[..., None], moved, proposed)
    pose = trial.x.index_copy(1, mobile, moved)
    if propagation is not None:
        # Blend the local boundary correction into the neighboring mobile
        # rows to avoid stretching the edge of the corrected region.
        sender, receiver, weight = propagation
        boundary = moved - proposed
        spread = torch.zeros_like(trial.x).index_copy(1, mobile, boundary)
        for _ in range(rings - 1):
            shared = torch.zeros_like(spread).index_add(1, receiver, spread[:, sender] * weight[receiver, None])
            spread = shared.index_copy(1, mobile, boundary)
        spread = spread.index_fill(1, mobile, 0.)
        adjustment = limit_vector(pose + spread - start.x, .99 * scene.geometry_oracle.motion_budget)
        pose = torch.where((spread != 0.).any(-1, keepdim=True), start.x + adjustment, pose)
    return State(pose, trial.q, trial.v, trial.omega, trial.history)


def _torch_edge_stretch_sweeps(x, first, last, inverse, target, travel, sweeps, activity_threshold):
    w_first, w_last = inverse[first], inverse[last]
    mobility = w_first + w_last
    for _ in range(sweeps):
        vector = x[:, last] - x[:, first]
        distance = vector.norm(dim=-1)
        excess = (distance - target).clamp_min(0.)
        active = (excess > activity_threshold) & (mobility > 0.)
        if not bool(active.any()):
            break
        impulse = (excess / (distance * mobility).clamp_min(1e-20)) * active
        shift = vector * impulse[..., None]
        update = torch.zeros_like(x)
        update.index_add_(1, first, w_first[:, None] * shift)
        update.index_add_(1, last, -w_last[:, None] * shift)
        degree = x.new_zeros(x.shape[:2])
        degree.index_add_(1, first, active.to(x.dtype))
        degree.index_add_(1, last, active.to(x.dtype))
        correction = update / degree.clamp_min(1.)[..., None]
        x = x + limit_vector(correction, travel)
    return x


def limit_extension(scene, start, trial, stretch_limit, *, sweeps=3, follow_pins=False):
    generation = getattr(scene, 'static_geometry_generation', 0)
    plan = getattr(scene, '_shell_extension_plan', None)
    if plan is None or plan[0] != generation:
        triangle = scene.triangles
        edges = torch.cat((triangle[:, (0, 1)], triangle[:, (1, 2)], triangle[:, (0, 2)]))
        edges = edges.sort(dim=-1).values.unique(dim=0)
        edge_length = (scene.rest_x[edges[:, 1]] - scene.rest_x[edges[:, 0]]).norm(dim=-1)
        inverse = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)
        fixed = ~scene.movable[edges]
        adjacent = torch.where(fixed.sum(-1) == 1)[0]
        moving = torch.where(fixed[adjacent, 0], edges[adjacent, 1], edges[adjacent, 0])
        shortest = inverse.new_full((scene.n,), float('inf')).scatter_reduce(
            0, moving, edge_length[adjacent], reduce='amin')
        ranked = torch.where(edge_length[adjacent] == shortest[moving], adjacent, len(edges))
        nearest = edges.new_full((scene.n,), len(edges)).scatter_reduce(0, moving, ranked, reduce='amin')
        attached = torch.where(nearest < len(edges))[0]
        anchor_edge = nearest[attached]
        anchors = torch.where(edges[anchor_edge, 0] == attached, edges[anchor_edge, 1], edges[anchor_edge, 0])
        plan = scene._shell_extension_plan = generation, edges, edge_length, inverse, attached, anchors, anchor_edge
    _, edges, edge_length, inverse, attached, anchors, anchor_edge = plan
    first, last = edges.unbind(-1)
    incoming_length = (start.x[:, last] - start.x[:, first]).norm(dim=-1)
    # Remove some existing excess each time a bounded sweep leaves an edge
    # stretched. The correction remains local even after a large forecast.
    target = torch.maximum(edge_length * stretch_limit, incoming_length - .10 * edge_length)
    travel = .12 * local_lengths(scene)[None, :, None]
    warp_edges = scene.metadata.get('warp_shell_edge_projection', False)
    if (trial.x.is_cuda and trial.x.dtype == torch.float64 and len(trial.x) == 1 and len(edges)
            and not torch.is_grad_enabled() and warp_edges):
        from .shell_stretch_gpu import bounded_edge_sweeps

        x = bounded_edge_sweeps(scene, trial.x, edges, inverse, target, travel, sweeps)
    else:
        activity_threshold = 1e-12 * target if warp_edges else 0.
        x = _torch_edge_stretch_sweeps(trial.x, first, last, inverse, target, travel, sweeps,
                                      activity_threshold)
    if len(attached):
        # Fixed edge anchors have zero mobility. Correct their nearest
        # incident edge without diluting its reaction over mobile neighbors.
        offset = x[:, attached] - x[:, anchors]
        length = offset.norm(dim=-1)
        budget = scene.geometry_oracle.motion_budget
        excess = (length - target[:, anchor_edge]).clamp_min(0.)
        if not follow_pins:
            excess = excess.clamp_max(.35 * budget)
        correction = offset * (excess / length.clamp_min(1e-20))[..., None]
        if follow_pins:
            past = start.x[:, attached]
            desired = x[:, attached] - correction
            permitted = past + limit_vector(desired - past, .99 * budget)
            if scene.metadata.get('shell_admission_maximum_stretch') is not None:
                fixed = x[:, anchors]
                maximum = target[:, anchor_edge]
                uncoupled = (excess > 0.) & ((permitted - fixed).norm(dim=-1) > maximum + 1e-12)
                if bool(uncoupled.any()):
                    position = _project_pinned_edge(x[:, attached], past, fixed, .99 * budget, maximum)
                    permitted = torch.where(uncoupled[..., None], position, permitted)
            x = x.index_copy(1, attached, torch.where((excess > 0.)[..., None], permitted, x[:, attached]))
        else:
            x = x.index_add(1, attached, -correction)
    return State(x, trial.q, trial.v, trial.omega, trial.history)


def _project_pinned_edge(proposal, before, anchor, travel, length):
    """Project a mobile vertex into the intersection of its two position bounds."""
    from torch.nn.functional import one_hot

    offset = anchor - before
    distance = offset.norm(dim=-1)
    direction = offset / distance.clamp_min(1e-20)[..., None]
    travel_only = before + limit_vector(proposal - before, travel)
    edge_only = anchor + limit_vector(proposal - anchor, length[..., None])
    axial = (distance.square() + travel**2 - length.square()) / (2. * distance).clamp_min(1e-20)
    center = before + axial[..., None] * direction
    radius = (travel**2 - axial.square()).clamp_min(0.).sqrt()
    radial = proposal - center
    radial = radial - (radial * direction).sum(-1, keepdim=True) * direction
    radial_size = radial.norm(dim=-1, keepdim=True)
    basis = one_hot(direction.abs().argmin(-1), 3).to(direction)
    fallback = torch.linalg.cross(direction, basis)
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    ring = center + radius[..., None] * torch.where(
        radial_size > 1e-20, radial / radial_size.clamp_min(1e-20), fallback)
    travel_valid = (travel_only - anchor).norm(dim=-1) <= length
    edge_valid = (edge_only - before).norm(dim=-1) <= travel
    position = torch.where(travel_valid[..., None], travel_only, ring)
    position = torch.where(edge_valid[..., None], edge_only, position)
    separated = distance > travel + length
    return torch.where(separated[..., None], before + travel * direction, position)


def _triangle_deformation(x, faces, rest_inverse):
    vertices = x[:, faces]
    edges = (vertices[:, :, 1:] - vertices[:, :, :1]).transpose(-1, -2)
    return edges @ rest_inverse


def _principal_triangle_stretch(gradient):
    first, last = gradient.unbind(-1)
    a, b, c = first.square().sum(-1), (first * last).sum(-1), last.square().sum(-1)
    largest = .5 * (a + c + torch.sqrt((a - c).square() + 4 * b.square()))
    return largest.clamp_min(0.).sqrt(), a, b, c


def _triangle_stretch_adjustment(gradient, axis, stretch, error, rest_inverse, inverse_mass):
    mapped = (rest_inverse @ axis[..., None])[..., 0]
    local = (gradient @ axis[..., None])[..., 0] / stretch.clamp_min(1e-20)[..., None]
    weights = torch.cat((-mapped.sum(-1, keepdim=True), mapped), -1)
    effective_mass = (weights.square() * inverse_mass).sum(-1).clamp_min(1e-20)
    step = weights * inverse_mass * (error / effective_mass)[..., None]
    return -step[..., None] * local[:, :, None], local, weights


def _accumulate_triangle_adjustment(x, faces, inverse_mass, adjustment, constrained, travel):
    update = torch.zeros_like(x).index_add(1, faces.flatten(), adjustment.flatten(1, 2))
    count = x.new_zeros(x.shape[:2]).index_add(1, faces.flatten(),
        (constrained[..., None] & (inverse_mass > 0.)).flatten(1).to(x.dtype))
    return x + limit_vector(update / count.clamp_min(1.)[..., None], travel)


def _bounded_stretch_sweep(x, start, faces, rest_inverse, inverse_mass, target, travel, movable, motion_budget):
    gradient = _triangle_deformation(x, faces, rest_inverse)
    stretch, a, b, c = _principal_triangle_stretch(gradient)
    excess = (stretch - target).clamp_min(0.)
    direction = .5 * torch.atan2(2 * b, a - c)
    axis = torch.stack((direction.cos(), direction.sin()), -1)
    adjustment, _, _ = _triangle_stretch_adjustment(gradient, axis, stretch, excess, rest_inverse, inverse_mass)
    candidate = _accumulate_triangle_adjustment(x, faces, inverse_mass, adjustment, excess > 0., travel)
    if motion_budget is not None:
        step = limit_vector(candidate - start, .99 * motion_budget)
        candidate = torch.where(movable[None, :, None], start + step, candidate)
    return candidate, (excess > 0.).any()


def limit_principal_stretch(scene, start, trial, stretch_limit, *, minimum_stretch=None,
                            sweeps=4, motion_envelope=False, single_corner_repair=False):
    """Project excessive in-plane strain along each triangle's principal direction."""
    faces = scene.triangles
    rest_inverse = scene.tri_Dm
    inverse_mass = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)
    inverse_mass = inverse_mass[faces]
    travel = .12 * local_lengths(scene)[None, :, None]

    def smallest(stretch, a, b, c):
        return (a * c - b.square()).clamp_min(0.).sqrt() / stretch.clamp_min(1e-20)

    previous, a0, b0, c0 = _principal_triangle_stretch(_triangle_deformation(start.x, faces, rest_inverse))
    target = (previous - .10).clamp_min(stretch_limit)
    warp_single_corner = scene.metadata.get('warp_shell_single_corner_projection', False)
    if (trial.x.is_cuda and trial.x.dtype == torch.float64 and len(trial.x) == 1
            and not torch.is_grad_enabled() and minimum_stretch is None
            and (not single_corner_repair or warp_single_corner)
            and scene.metadata.get('warp_shell_principal_projection', False)):
        from .shell_stretch_gpu import bounded_stretch_sweeps

        budget = scene.geometry_oracle.motion_budget if motion_envelope else None
        corner_budget = .99 * scene.geometry_oracle.motion_budget if single_corner_repair else None
        x = bounded_stretch_sweeps(scene, trial.x, start.x, faces, rest_inverse, inverse_mass, target, travel,
                                   sweeps, budget, single_corner_budget=corner_budget)
        return State(x, trial.q, trial.v, trial.omega, trial.history)
    if (trial.x.is_cuda and not torch.is_grad_enabled() and minimum_stretch is None
            and not single_corner_repair and scene.metadata.get('fuse_shell_principal_projection', False)):
        from .compiled_contact import evaluate

        x = trial.x
        budget = scene.geometry_oracle.motion_budget if motion_envelope else None
        for _ in range(sweeps):
            candidate, active = evaluate(_bounded_stretch_sweep, x, start.x, faces, rest_inverse, inverse_mass,
                                         target, travel, scene.movable, budget)
            if not bool(active):
                break
            x = candidate
        return State(x, trial.q, trial.v, trial.omega, trial.history)
    minimum = None
    if minimum_stretch is not None:
        minimum = (smallest(previous, a0, b0, c0) + .10).clamp_max(minimum_stretch)
    x = trial.x
    for _ in range(sweeps):
        gradient = _triangle_deformation(x, faces, rest_inverse)
        stretch, a, b, c = _principal_triangle_stretch(gradient)
        excess = (stretch - target).clamp_min(0.)
        active = excess > 0.
        compressed = None
        if minimum is not None:
            compressed = smallest(stretch, a, b, c)
            deficit = (minimum - compressed).clamp_min(0.)
        constrained = active if compressed is None else active | (deficit > 0.)
        if not bool(constrained.any()):
            break
        # atan2 also provides a deterministic axis for diagonal or
        # isotropic metrics, without a batched singular value decomposition.
        direction_angle = .5 * torch.atan2(2 * b, a - c)
        axis = torch.stack((direction_angle.cos(), direction_angle.sin()), -1)
        adjustment, local, weights = _triangle_stretch_adjustment(
            gradient, axis, stretch, excess, rest_inverse, inverse_mass)
        if single_corner_repair:
            # With two prescribed corners, each fixed singular direction
            # gives a ball for the one movable vertex. Intersect it with the
            # accepted step's motion envelope before averaging corrections.
            single = (inverse_mass > 0.).sum(-1) == 1
            batch, face = torch.where(active & single)
            if len(face):
                slot = inverse_mass[face].argmax(-1)
                vertex = faces[face, slot]
                weight = weights[batch, face, slot]
                useful = weight.abs() > 1e-12
                batch, face, slot, vertex, weight = (item[useful] for item in
                                                      (batch, face, slot, vertex, weight))
                point = x[batch, vertex]
                center = point - local[batch, face] * (stretch[batch, face] / weight)[:, None]
                maximum = target[batch, face] / weight.abs()
                position = _project_pinned_edge(
                    point, start.x[batch, vertex], center, .99 * scene.geometry_oracle.motion_budget, maximum)
                adjustment[batch, face, slot] = position - point
        if compressed is not None:
            short_axis = torch.stack((-axis[..., 1], axis[..., 0]), -1)
            inflate, _, _ = _triangle_stretch_adjustment(
                gradient, short_axis, compressed, -deficit, rest_inverse, inverse_mass)
            adjustment = adjustment + inflate
        x = _accumulate_triangle_adjustment(x, faces, inverse_mass, adjustment, constrained, travel)
        if motion_envelope:
            # Leave pins at the exact commanded endpoint. Constrain each
            # mobile vertex to the collision envelope of this same step.
            correction = limit_vector(x - start.x, .99 * scene.geometry_oracle.motion_budget)
            x = torch.where(scene.movable[None, :, None], start.x + correction, x)
    return State(x, trial.q, trial.v, trial.omega, trial.history)


def project_static_box_contact(scene, start, trial):
    """Slide a shell vertex along the first stationary box face it reaches."""
    center, rotation, half_size, radius = scene.shell_static_box
    count = len(radius)
    inverse = so3.conjugate(rotation)
    before = so3.rotate(inverse, start.x[:, :count] - center)
    proposal = so3.rotate(inverse, trial.x[:, :count] - center)
    travel = proposal - before
    extent = half_size + radius[:, None]
    moving_axis = travel.abs() > 1e-12
    speed = torch.where(moving_axis, travel, 1.)
    first = (-extent - before) / speed
    last = (extent - before) / speed
    entry_axis = torch.where(moving_axis, first.minimum(last), -torch.inf)
    exit_axis = torch.where(moving_axis, first.maximum(last), torch.inf)
    entry, axis = entry_axis.max(-1)
    exit_time = exit_axis.amin(-1)
    inside_static_axes = (moving_axis | (before.abs() <= extent)).all(-1)
    contact = (entry >= 0.) & (entry <= 1.) & (entry <= exit_time) & inside_static_axes
    contact = contact & scene.movable[:count]
    normal_axis = torch.nn.functional.one_hot(axis, 3).to(travel)
    correction = -(1. - entry).clamp(0., 1.)[..., None] * travel * normal_axis * contact[..., None]
    adjusted = trial.x[:, :count] + so3.rotate(rotation, correction)
    return State(torch.cat((adjusted, trial.x[:, count:]), 1), trial.q, trial.v, trial.omega, trial.history)


def install_pinned_shell_box(scene, model, payload, newton):
    import numpy as np

    shape, = np.flatnonzero((model.shape_body.numpy() == payload)
                            & (model.shape_type.numpy() == int(newton.GeoType.BOX)))
    owner = model.particle_count + payload
    local = scene.rest_x.new_tensor(model.shape_transform.numpy()[shape])
    half = scene.rest_x.new_tensor(model.shape_scale.numpy()[shape])
    upward = -scene.gravity.reshape(-1, 3)[0]
    upward = upward / upward.norm().clamp_min(1e-20)
    scene.pinned_shell_box = owner, local[:3] - scene.body_com[owner], local[3:], half, upward
    scene.pinned_shell_box_allowance = .5 * float(model.particle_radius.numpy().min())


def box_sheet_gap(scene, state, *, witnesses=False):
    """Evaluate the lower box face against actual pinned-shell triangles."""
    from .inference_kinematics import memoize

    owner, center, local_q, half, upward = scene.pinned_shell_box
    fused = getattr(scene, 'fused_box_sheet_witnesses', False)
    return memoize('box_sheet_projection', scene,
                   (state.x, state.q, scene.triangles, center, local_q, half, upward),
                   (owner, witnesses, fused), lambda: _box_sheet_gap(scene, state, witnesses=witnesses))


def _box_sheet_gap(scene, state, *, witnesses):
    owner, center, local_q, half, upward = scene.pinned_shell_box
    fused_projection = (getattr(scene, 'fused_box_sheet_witnesses', False) and not torch.is_grad_enabled()
                        and state.x.dtype == torch.float64 and len(scene.triangles))
    nearest_projection = fused_projection and witnesses and state.x.device.type == 'cpu'
    if nearest_projection and getattr(scene, 'fuse_box_sheet_probe_transform', False):
        from .box_sheet_witnesses import nearest_box_cpu

        return nearest_box_cpu(state.x, state.q, scene.triangles, owner, (center, local_q, half, upward))
    orientation = so3.multiply(state.q[:, owner], local_q)
    direction = so3.rotate(so3.conjugate(orientation), upward)
    axis = direction.abs().argmax(-1)
    basis = torch.nn.functional.one_hot(axis, 3).to(half)
    face = -basis * direction.sign() * half
    signs = half.new_tensor([[-1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [-1., 1., 1.],
                             [1., -1., -1.], [1., -1., 1.], [1., 1., -1.], [1., 1., 1.], [0., 0., 0.]])
    probes = face[:, None] + signs * (1. - basis[:, None]) * half
    probes = (state.x[:, owner, None] + so3.rotate(state.q[:, owner], center)[:, None]
              + so3.rotate(orientation[:, None], probes))
    if nearest_projection:
        from .box_sheet_witnesses import nearest_cpu

        nearest, u, v, triangles = nearest_cpu(state.x, scene.triangles, probes, upward)
    elif fused_projection:
        from .box_sheet_witnesses import project
        gap, u, v = project(state.x, scene.triangles, probes, upward, barycentric=witnesses)
    else:
        triangles = state.x[:, scene.triangles]
        anchor, second, third = triangles.unbind(2)
        edge1, edge2 = second - anchor, third - anchor
        delta = probes[:, :, None] - anchor[:, None]
        determinant = torch.linalg.cross(edge1, edge2) @ upward
        nondegenerate = determinant.abs() > 1e-12
        denominator = torch.where(nondegenerate, determinant, 1.)[:, None]
        u = (torch.linalg.cross(delta, edge2[:, None]) @ upward) / denominator
        v = (torch.linalg.cross(edge1[:, None], delta) @ upward) / denominator
        on_shell = nondegenerate[:, None] & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1. + 1e-7)
        gap = (delta @ upward) - u * (edge1 @ upward)[:, None] - v * (edge2 @ upward)[:, None]
        gap = gap.masked_fill(~on_shell, torch.inf)
    if not witnesses:
        return gap.amin(dim=(1, 2))
    if not nearest_projection:
        nearest, triangles = gap.min(-1)
        selected = triangles[..., None]
        u, v = u.gather(-1, selected)[..., 0], v.gather(-1, selected)[..., 0]
    weights = torch.stack((1. - u - v, u, v), -1)
    keep = torch.cat(((signs[:8] @ basis.T).T > 0., torch.ones_like(nearest[:, -1:], dtype=torch.bool)), 1)
    return nearest.masked_fill(~keep, torch.inf), probes, scene.triangles[triangles], weights


def separate_box_from_sheet(scene, state, allowance, *, rigid_contacts=None):
    """Apply a local normal separation within the current collision envelope."""
    owner, _, _, _, upward = scene.pinned_shell_box
    if scene.metadata.get('couple_box_sheet_contact', False):
        state = _project_box_sheet_overlap(scene, state, allowance, rigid_contacts)
    shift = (-allowance - box_sheet_gap(scene, state)).clamp_min(0.)
    valid = shift <= .25 * scene.geometry_oracle.motion_budget
    step = torch.where(valid, shift, 0.)[:, None, None] * upward
    index = scene.triangles.new_tensor([owner])
    return State(state.x.index_add(1, index, step), state.q, state.v, state.omega, state.history), valid


def box_sheet_impact_step_limit(scene, state, maximum_dt, minimum_dt):
    """Shorten a fast approach only when the actual sheet can be reached."""
    owner, _, _, half, upward = scene.pinned_shell_box
    speed = -(state.v[:, owner] @ upward) + half.norm() * state.omega[:, owner].norm(dim=-1)
    if not bool((speed > .06).any()):
        return maximum_dt
    clearance = box_sheet_gap(scene, state).clamp_min(0.)
    approaching = (speed > .06) & (clearance < maximum_dt * speed + .001)
    step = (.00075 / speed.clamp_min(.06)).clamp(minimum_dt, maximum_dt)
    return float(torch.where(approaching, step, maximum_dt).amin())


def patch_stretch_scale(scene, x, change, limit):
    """Find the safe fraction of a local correction under a principal strain bound."""
    faces = scene.triangles
    position = x[:, faces]
    movement = change[:, faces]
    base = (position[:, :, 1:] - position[:, :, :1]).transpose(-1, -2) @ scene.tri_Dm
    direction = (movement[:, :, 1:] - movement[:, :, :1]).transpose(-1, -2) @ scene.tri_Dm

    def squared_stretch(gradient):
        first, second = gradient.unbind(-1)
        a = first.square().sum(-1)
        b = (first * second).sum(-1)
        c = second.square().sum(-1)
        return .5 * (a + c + ((a - c).square() + 4 * b.square()).sqrt())

    # Keep the current strain allowance. The spectral norm is convex
    # along the proposed displacement, so a feasible prefix can be bisected.
    ceiling = squared_stretch(base).clamp_min(limit**2) + 1e-12
    full = (squared_stretch(base + direction) <= ceiling).all(-1)
    low = full.to(x)
    if not bool(full.all()):
        high = torch.ones_like(low)
        for _ in range(8):
            mid = .5 * (low + high)
            fits = (squared_stretch(base + mid[:, None, None, None] * direction) <= ceiling).all(-1)
            low = torch.where(fits, mid, low)
            high = torch.where(fits, high, mid)
    return low[:, None, None]


def bound_supported_box_transport(scene, start, trial, contacts, dt):
    """Bound unexplained box displacement while cloth support persists."""
    owner, _, _, _, up = scene.pinned_shell_box
    if _box_is_held(scene, start, contacts.rigid, owner):
        return trial
    old_gap, _, old_vertices, _ = box_sheet_gap(scene, start, witnesses=True)
    gap, probes, vertices, weights = box_sheet_gap(scene, trial, witnesses=True)
    allowance = scene.pinned_shell_box_allowance
    if scene.metadata.get('predict_box_sheet_normal_contact', False):
        allowance *= 2.
    previous_support = old_gap <= allowance
    support = gap <= allowance
    if not bool((previous_support.any(-1) & support.any(-1)).all()):
        return trial

    ids = scene.triangles.new_tensor([owner])
    v = (trial.x - start.x) / dt
    turn = so3.log(so3.multiply(trial.q[:, owner], so3.conjugate(start.q[:, owner])))
    spin = turn / dt
    angular = trial.omega.index_copy(1, ids, spin[:, None])
    transport = State(trial.x, trial.q, v, angular, trial.history)
    contact = _project_box_sheet_witness_rates(
        scene, transport, support[0], probes, vertices, weights, contacts, dt)
    patch = torch.cat((old_vertices[previous_support], vertices[support])).unique()
    if scene.metadata.get('limit_box_contact_transport_strain', False) and contact is not transport:
        limit = scene.metadata['shell_principal_stretch_limit']
        displacement = torch.zeros_like(v).index_copy(1, patch, dt * (contact.v[:, patch] - v[:, patch]))
        scale = patch_stretch_scale(scene, trial.x, displacement, limit)
        # Restrict both bodies' share of the same impulse together.
        contact = State(contact.x, contact.q, v + scale * (contact.v - v),
                        angular + scale * (contact.omega - angular), contact.history)
    bounded = _bound_box_sheet_energy(scene, start, contact, contacts, owner, dt, None, None, patch=patch)
    cloth = dt * (contact.v[:, patch] - v[:, patch])
    if (torch.equal(bounded.v[:, owner], v[:, owner]) and torch.equal(bounded.omega[:, owner], spin)
            and not bool(cloth.any())):
        return trial
    scene.metadata['supported_box_transport_corrections'] = scene.metadata.get('supported_box_transport_corrections', 0) + 1
    # Retain the measured normal correction. The energy test can limit
    # tangential motion and rocking without adding upward separation.
    speed = bounded.v[:, owner]
    inward = (contact.v[:, owner] @ up).clamp_max(0.) - (speed @ up).clamp_max(0.)
    position = start.x[:, owner] + dt * (speed + inward[:, None] * up)
    orientation = so3.normalize(so3.multiply(so3.exp(dt * bounded.omega[:, owner]), start.q[:, owner]))
    x = trial.x.index_add(1, patch, cloth)
    moved = State(x.index_copy(1, ids, position[:, None]),
                  trial.q.index_copy(1, ids, orientation[:, None]), trial.v, trial.omega, trial.history)
    if scene.metadata.get('reproject_box_contact_transport_strain', False) and bool(cloth.any()):
        # Redistribute the transport over adjacent movable vertices. The
        # caller rechecks the resulting box gap before admitting the step.
        moved = limit_principal_stretch(
            scene, start, moved, scene.metadata['shell_principal_stretch_limit'],
            minimum_stretch=scene.metadata.get('shell_principal_minimum_stretch'),
            sweeps=scene.metadata.get('shell_principal_stretch_sweeps', 4))
    return moved


def project_box_sheet_rates(scene, state, accepted, *, rigid_contacts=None, sheet_contacts=None, dt=None,
                            start=None, force=None, torque=None):
    """Enforce closing speed at the same cloth geometry used for overlap admission."""
    if len(state.x) != 1:
        raise ValueError('The native box and shell runtime owns one physical state')
    owner = scene.pinned_shell_box[0]
    if rigid_contacts is not None and _box_is_held(scene, state, rigid_contacts, owner):
        return state
    gap, probes, triangles, weights = box_sheet_gap(scene, state, witnesses=True)
    allowance = scene.pinned_shell_box_allowance
    clearance = None
    if dt is not None and scene.metadata.get('predict_box_sheet_normal_contact', False):
        thickness = 2. * allowance
        contact = (gap[0] <= 1.25 * thickness) & accepted[0]
        clearance = (gap[0] - thickness).clamp_min(0.)
    else:
        contact = (gap[0] <= allowance + 1e-7) & accepted[0]
    result = _project_box_sheet_witness_rates(
        scene, state, contact, probes, triangles, weights, sheet_contacts, dt, clearance=clearance)
    if result is state or sheet_contacts is None:
        return result
    if start is not None and scene.metadata.get('bound_pinned_shell_energy', False):
        result = _bound_box_sheet_energy(scene, start, result, sheet_contacts, owner, dt, force, torque)
    return result


def _project_box_sheet_witness_rates(scene, state, contact, probes, triangles, weights, sheet_contacts, dt,
                                     *, clearance=None):
    owner = scene.pinned_shell_box[0]
    selected = torch.where(contact)[0]
    if not len(selected):
        return state
    vertices = triangles[0, selected]
    owners = torch.cat((vertices.new_full((len(vertices), 1), owner), vertices), 1)
    lever = probes[0, selected] - state.x[0, owner]
    weights = weights[0, selected]
    upward = scene.pinned_shell_box[-1]
    a, b, c = state.x[0, vertices].unbind(1)
    normal = torch.linalg.cross(b - a, c - a)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    facing = normal @ upward
    normal = torch.where((facing < 0.)[:, None], -normal, normal)
    # The height query selects support. Nearly vertical faces cannot
    # provide a well-conditioned support witness for that query.
    normal = torch.where((facing.abs() > .25)[:, None], normal, upward)
    rows = _box_sheet_jacobians(lever, weights, normal[:, None])[:, :, 0]
    rates = torch.cat((state.v, state.omega), -1)
    closing = -(rows * rates[:, owners]).sum((-1, -2))
    if clearance is not None:
        closing = closing - clearance[selected] * (normal @ upward) / dt
    change, impulse = _solve_normal_contact_projection(scene, state, owners, rows, closing)
    rates = rates + change
    normal_result = State(state.x, state.q, rates[..., :3], rates[..., 3:], state.history)
    if sheet_contacts is None:
        return normal_result
    return _project_box_sheet_friction(scene, normal_result, sheet_contacts, dt, owners,
                                       lever, weights, normal, impulse, upward)


def _bound_box_sheet_energy(scene, start, state, contacts, owner, dt, force, torque, *, patch=None):
    """Limit energy acquired by the free box and clamped sheet at a loaded patch."""
    count = scene.metadata['particle_count']
    supported = contacts.soft.ports.owners[:, 0] == owner
    if not bool(supported.any()):
        return state
    # The pad no longer drives the free box. Account for gravity, any
    # applied forces, and energy stored in the measured compliant contact.
    soft = contacts.soft
    incoming = soft.geometry(start, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    outgoing = soft.geometry(state, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    if soft.mesh_force_filter is not None:
        incoming = incoming * soft.mesh_force_filter(start, scene.body_com)
        outgoing = outgoing * soft.mesh_force_filter(state, scene.body_com)
    release = .5 * (contacts.soft_material.stiffness * supported *
                    (incoming.clamp_min(0.).square() - outgoing.clamp_min(0.).square())).sum(-1)
    particles = torch.arange(count, device=state.x.device) if patch is None else patch
    ids = torch.cat((particles, scene.triangles.new_tensor([owner])))
    mass = scene.mass[ids]
    gravity = scene.gravity.reshape(-1, 3)[0]
    external = mass[:, None] * gravity
    if force is not None:
        external = external + force[:, ids]
    external = external * scene.movable[ids, None]
    travel = state.x[:, ids] - start.x[:, ids]
    work = (external * travel).sum((-1, -2))
    if torque is not None:
        turn = so3.log(so3.multiply(state.q[:, owner], so3.conjugate(start.q[:, owner])))
        work = work + (torque[:, owner] * turn).sum(-1)
    elastic = _shell_elastic_energy(scene, torch.stack((start.x[:, :count], state.x[:, :count]), 1), patch=patch)

    def kinetic(value):
        rotation = so3.matrix(value.q[:, owner])
        inertia = rotation @ scene.inertia[owner] @ rotation.transpose(-1, -2)
        spin = value.omega[:, owner, :, None]
        return .5 * ((mass * value.v[:, ids].square().sum(-1)).sum(-1) +
                     (spin.transpose(-1, -2) @ inertia @ spin).flatten(-2).sum(-1))

    integration_defect = .5 * dt**2 * (external.square().sum(-1) / mass.clamp_min(1e-20)).sum(-1)
    available = kinetic(start) + elastic[:, 0] - elastic[:, 1] + work + release + integration_defect
    scale = (available.clamp_min(0.) / kinetic(state).clamp_min(1e-30)).clamp_max(1.).sqrt()
    velocity = state.v.index_copy(1, ids, state.v[:, ids] * scale[:, None, None])
    body = ids[-1:]
    spin = state.omega.index_copy(1, body, state.omega[:, body] * scale[:, None, None])
    return State(state.x, state.q, velocity, spin, state.history)


def _box_sheet_contact_rows(scene, state):
    owner, _, _, _, upward = scene.pinned_shell_box
    gap, probes, triangles, weights = box_sheet_gap(scene, state, witnesses=True)
    vertices = triangles[0]
    owners = torch.cat((vertices.new_full((len(vertices), 1), owner), vertices), 1)
    lever = probes[0] - state.x[0, owner]
    rows = _box_sheet_jacobians(lever, weights[0], upward.expand(len(lever), 1, 3))[:, :, 0]
    return gap, owners, rows


def _box_sheet_jacobians(lever, weights, axes):
    rotation_axis = torch.linalg.cross(lever[:, None].expand_as(axes), axes)
    rigid = torch.cat((axes, rotation_axis), -1)
    cloth = -weights[:, None, :, None] * axes[:, :, None]
    return torch.cat((rigid[:, :, None], torch.nn.functional.pad(cloth, (0, 3))), 2)[None]


def _project_box_sheet_friction(scene, state, contacts, dt, owners, lever, weights, normal, normal_impulse, up):
    """Project late slip within the loaded sheet's measured Coulomb budget."""
    owner = scene.pinned_shell_box[0]
    soft = contacts.soft
    eligible = ((soft.ports.owners[:, 0] == owner) & ((-soft.normal @ up) > .75)
                & (contacts.soft_material.stiffness > 0.))
    if not bool(eligible.any()):
        return state
    depth = soft.geometry(state, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    eligible = eligible[None].expand_as(depth)
    if soft.mesh_force_filter is not None:
        eligible = eligible & soft.mesh_force_filter(state, scene.body_com)
    load = (depth.clamp_min(0.) * contacts.soft_material.stiffness * eligible).sum(-1)
    # Estimate the normal force from the measured compression. Bound
    # numerical overlap spikes by the load of a broad supported footprint.
    weight = scene.mass[owner] * (scene.gravity.reshape(-1, 3)[0] @ -up)
    friction = (contacts.soft_material.friction * eligible).amax(-1)
    bound = friction[:, None] * (normal_impulse + dt * load.clamp_max(weight)[:, None] / len(owners))
    if not bool((bound > 0.).any()):
        return state

    axes = _contact_tangent_axes(normal)
    rows = _box_sheet_jacobians(lever, weights, axes)
    return _project_contact_tangent_rates(scene, state, owners, rows, bound)


def _contact_tangent_axes(normal):
    axis = torch.eye(3, device=normal.device, dtype=normal.dtype)[normal.abs().argmin(-1)]
    first = torch.linalg.cross(normal, axis)
    first = first / first.norm(dim=-1, keepdim=True)
    return torch.stack((first, torch.linalg.cross(normal, first)), 1)


def _project_contact_tangent_rates(scene, state, owners, rows, bound, *, movable=None, carrier_speed=None,
                                   spread=0.):
    from .surface_joint_system import inverse_mass

    rows = rows.flatten(1, 2)
    ids = owners.repeat_interleave(2, 0)
    rates = torch.cat((state.v, state.omega), -1)
    target = -(rows * rates[:, ids]).sum((-1, -2))
    if carrier_speed is not None:
        target = target + carrier_speed.flatten(1)
    if spread:
        from .shell_tangent_mobility import patch_friction_change

        change = patch_friction_change(scene, ids, rows, target, bound, spread, _contact_tangent_impulses)
        v = state.v + torch.nn.functional.pad(change, (0, 0, 0, scene.n - change.shape[1]))
        return State(state.x, state.q, v, state.omega, state.history)
    mobility = (inverse_mass(scene, state)[:, ids] @ rows[..., None])[..., 0]
    if movable is not None:
        mobility = mobility * movable[ids][None, :, :, None]
    same_owner = (ids[:, None, :, None] == ids[None, :, None, :]).to(rows)
    gram = torch.einsum('brik,bsjk,rsij->brs', rows, mobility, same_owner)
    impulse = _contact_tangent_impulses(gram, target, bound)
    change = torch.zeros_like(rates).index_add(
        1, ids.flatten(), (mobility * impulse[..., None, None]).flatten(1, 2))
    rates = rates + change
    return State(state.x, state.q, rates[..., :3], rates[..., 3:], state.history)


def _contact_tangent_impulses(gram, target, bound):
    step = gram.abs().sum(-1).amax(-1, keepdim=True).clamp_min(1e-20).reciprocal()
    impulse = torch.zeros_like(target)
    for _ in range(12):
        gradient = target - (gram @ impulse[..., None])[..., 0]
        direction = (impulse + step * gradient).reshape(len(target), -1, 2)
        impulse = limit_vector(direction, bound[..., None]).flatten(1)
    return impulse


def _project_box_sheet_overlap(scene, state, allowance, rigid_contacts):
    from .rigid_contact_solver import move

    owner, _, _, _, _ = scene.pinned_shell_box
    gap, owners, rows = _box_sheet_contact_rows(scene, state)
    error = -allowance - gap
    if not bool((error > 0.).any()) or _box_is_held(scene, state, rigid_contacts, owner):
        return state
    nearby = torch.where(error[0] >= -.0002)[0]
    correction, _ = _solve_normal_contact_projection(scene, state, owners[nearby], rows[:, nearby],
                                                      error[:, nearby] + 1e-7)
    travel = correction[..., :3].norm(dim=-1) + scene.body_radius * correction[..., 3:].norm(dim=-1)
    bound = .15 * scene.geometry_oracle.motion_budget
    amount = (bound / travel.amax(-1).clamp_min(bound))[:, None].expand_as(travel)
    return move(scene, state, correction, amount)


def project_passive_momentum(scene, start, trial, rates, contacts, force, dt, *, drive=None):
    """Conserve bulk momentum in free flight and remove inward supported motion."""
    count = scene.metadata['particle_count']
    if not count or len(scene.fixed_particle_ids) or len(scene.tets):
        raise ValueError('Passive shell momentum requires one unpinned shell')
    soft = contacts.soft
    owner = soft.ports.owners[:, 0]
    points, _, depth = soft.geometry(start, scene.body_com, jacobian=False)
    enabled = contacts.soft_material.stiffness > 0.
    use_stationary_friction = scene.metadata.get('stationary_shell_friction', False)
    moving_threshold = 0. if use_stationary_friction else -.002
    physical_work = drive is not None and scene.metadata.get('physical_shell_contact_work', False)
    moving_depth = depth - soft.shape_margin if physical_work else depth
    moving_load = (moving_depth > moving_threshold) & enabled & scene.movable[owner]
    if use_stationary_friction and soft.mesh_force_filter is not None:
        moving_load = moving_load & soft.mesh_force_filter(start, scene.body_com)
    loaded = bool(moving_load.any())
    bound_loaded_energy = scene.metadata.get('bound_loaded_shell_energy', False)
    if loaded and not bound_loaded_energy:
        return trial, rates

    mass = scene.mass[:count]
    gravity = scene.gravity.reshape(-1, 3)[0]
    up = -gravity / gravity.norm().clamp_min(1e-12)
    support = ((depth >= -.0002) & enabled & ~scene.movable[owner] &
               ((soft.normal @ up) >= .98))
    pressure = None
    selected = None
    if loaded and scene.metadata.get('bound_single_sided_shell_momentum', False) and bool(support.any()):
        selected = torch.where(moving_load.any(0))[0]
        drivers = owner[selected]
        normals = soft.normal[selected]
        opposite = (normals @ normals.T < -.75) & (drivers[:, None] != drivers)
        if not bool(opposite.any()):
            strength = (depth[:, selected] - soft.shape_margin[selected]).clamp_min(0.)
            pressure = (strength * contacts.soft_material.stiffness[selected]
                        * moving_load[:, selected])[..., None] * normals
    budget = _moving_surface_work(scene, contacts, start, trial, dt, drive=drive) if loaded else 0.
    energy_dt = dt if scene.metadata.get('step_scaled_shell_energy_tolerance', False) else None
    if (loaded and physical_work and energy_dt is None
            and scene.metadata.get('step_scaled_quiet_shell_grasp_energy', False)):
        jaws = owner[None] == scene.soft_jaw_drive_owners[:, None]
        bilateral = (moving_load[:, None] & jaws).any(-1).all()
        other_load = (moving_load & ~jaws.any(0)).any()
        if bool(bilateral & ~other_load):
            end_points = soft.geometry(trial, scene.body_com, jacobian=False)[0]
            speed = (end_points[:, :, 0] - points[:, :, 0]).norm(dim=-1) / dt
            if bool((speed * moving_load).amax() < .025):
                energy_dt = dt
                scene.metadata['quiet_shell_step_energy_intervals'] += 1
    damp_blocked = scene.metadata.get('dissipate_blocked_shell_deformation', False)
    if loaded and pressure is None:
        transport, endpoint_rate = trial.x[:, :count], rates[:, :count, :3]
        if scene.metadata.get('bound_loaded_shell_vertical_transport', False):
            transport, endpoint_rate = _bound_lateral_grasp_lift(
                scene, start, trial, transport, endpoint_rate, soft, moving_load, points, depth, mass, up, dt)
        position, velocity = _bound_passive_energy(
            scene, start, transport, endpoint_rate, mass, gravity, force,
            moving_surface_work=budget, movement_dt=energy_dt, step_dt=dt)
        if damp_blocked or scene.metadata.get('damp_stalled_shell_rates', False):
            velocity = _damp_stalled_shape_rates(
                scene, start, position, velocity, soft, moving_load, mass, dt, near_stall=damp_blocked)
        x = torch.cat((position, trial.x[:, count:]), 1)
        v = torch.cat((velocity, rates[:, :count, 3:]), -1)
        return State(x, trial.q, trial.v, trial.omega, trial.history), torch.cat((v, rates[:, count:]), 1)

    weights = mass / mass.sum()
    now = (start.v[:, :count] * weights[:, None]).sum(1)
    free = now + dt * gravity
    if force is not None:
        free = free + dt * force[:, :count].sum(1) / mass.sum()
    if pressure is not None:
        free = free + dt * pressure.sum(1) / mass.sum()
    normal_speed = (free @ up).clamp_max(0.) * support.any(-1)
    if scene.metadata.get('bound_stationary_shell_support_load', False) and bool(support.any()):
        endpoint_depth = soft.geometry(trial, scene.body_com, jacobian=False)[-1]
        before_pressure = (depth - soft.shape_margin).clamp_min(0.)
        after_pressure = (endpoint_depth - soft.shape_margin).clamp_min(0.)
        normal_force = (.5 * (before_pressure + after_pressure) * contacts.soft_material.stiffness
                        * support * (soft.normal @ up)).sum(-1)
        # An isolated witness can only remove the momentum transmitted by
        # its finite compressive load, even when it touches a static table.
        normal_speed = normal_speed.maximum(-dt * normal_force / mass.sum())
    rate = free - normal_speed[:, None] * up
    if use_stationary_friction and len(owner):
        stationary = support & (soft.body_local_velocity == 0.).all(-1)
        coefficient = (contacts.soft_material.friction * stationary).amax(-1)
        tangent = rate - (rate @ up)[:, None] * up
        rate = rate - limit_vector(tangent, (-normal_speed * coefficient)[:, None])
    movement = trial.x[:, :count] - start.x[:, :count]
    learned_transport = (movement * weights[:, None]).sum(1)
    learned_rate = (rates[:, :count, :3] * weights[:, None]).sum(1)
    # The support impulse removes inward normal momentum. Geometry checks
    # still evaluate all individual contact points after the bulk update.
    shift = dt * rate - learned_transport
    x = torch.cat((trial.x[:, :count] + shift[:, None], trial.x[:, count:]), 1)
    velocity = rates[:, :count, :3] + (rate - learned_rate)[:, None]
    if scene.metadata.get('project_passive_shell_spin', False):
        before = start.x[:, :count]
        radius = before - (before * weights[:, None]).sum(1, keepdim=True)
        moment = radius.transpose(-1,-2) @ (radius * mass[:, None])
        eye = torch.eye(3, device=x.device, dtype=x.dtype)
        trace = moment.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
        inertia = (trace + 1e-9 * trace.clamp_min(1e-12)) * eye - moment
        free_spin = (torch.linalg.cross(radius, start.v[:, :count]) * mass[:, None]).sum(1)
        if force is not None:
            free_spin = free_spin + dt * torch.linalg.cross(radius, force[:, :count]).sum(1)
        if pressure is not None:
            center = (before * weights[:, None]).sum(1, keepdim=True)
            contact_levers = points[:, selected, 1] - center
            free_spin = free_spin + dt * torch.linalg.cross(contact_levers, pressure).sum(1)
        # A loaded stationary footprint can absorb angular momentum from
        # the support impulse. A shell in flight keeps its free spin.
        impact_budget = mass.sum() * (-normal_speed) * radius.norm(dim=-1).amax(-1)
        target_spin = free_spin - limit_vector(free_spin, impact_budget[:, None])
        pose_rate = (x[:, :count] - before) / dt
        incoming = torch.stack((pose_rate, velocity), 1)
        spin = (torch.linalg.cross(radius[:, None], incoming) * mass[:, None]).sum(2)
        change = target_spin[:, None] - spin
        correction = torch.linalg.solve_ex(inertia, change.transpose(-1,-2))[0].transpose(-1,-2)
        correction = limit_vector(correction * dt, .025) / dt
        center = (x[:, :count] * weights[:, None]).sum(1,keepdim=True)
        orientation = so3.exp(dt * correction[:, :1])
        local = so3.rotate(orientation, x[:, :count] - center)
        x = torch.cat((center + local, x[:, count:]), 1)
        velocity = velocity + torch.linalg.cross(correction[:, 1:].expand_as(local), local)
    if scene.metadata.get('bound_passive_shell_energy', False):
        position, velocity = _bound_passive_energy(scene, start, x[:, :count], velocity, mass, gravity, force,
                                                    moving_surface_work=budget,
                                                    bulk=(dt * rate, rate - now), movement_dt=energy_dt, step_dt=dt)
        if damp_blocked:
            velocity = _damp_stalled_shape_rates(
                scene, start, position, velocity, soft, moving_load | support, mass, dt, near_stall=True)
        x = torch.cat((position, x[:, count:]), 1)
    particle_rates = torch.cat((velocity, rates[:, :count, 3:]), -1)
    return State(x, trial.q, trial.v, trial.omega, trial.history), torch.cat((particle_rates, rates[:, count:]), 1)


def _bound_lateral_grasp_lift(scene, start, trial, transport, rate, soft, loaded, previous, depth, mass, up, dt):
    """Limit vertical bulk injection through lateral, drive-loaded witnesses."""
    from .actuated_response import actuated_nodes

    owner = soft.ports.owners[:, 0]
    material = loaded & (depth >= soft.shape_margin)
    drive = material & actuated_nodes(scene)[owner]
    can_push_up = material & ((soft.normal @ up) > .35)
    apply = drive.any(-1) & ~can_push_up.any(-1)
    if not bool(apply.any()):
        return transport, rate
    current = soft.geometry(trial, scene.body_com, jacobian=False)[0]
    normal_travel = ((current[:, :, 0] - previous[:, :, 0]) @ up).masked_fill(~drive, 0.)
    weights = mass / mass.sum()
    count = len(mass)
    incoming = ((start.v[:, :count] @ up) * weights).sum(-1)
    maximum = normal_travel.amax(-1).clamp_min(0.).maximum(dt * incoming)
    move = (((transport - start.x[:, :count]) @ up) * weights).sum(-1)
    speed = ((rate @ up) * weights).sum(-1)
    transport = transport - ((move - maximum).clamp_min(0.) * apply)[:, None, None] * up
    rate = rate - ((speed - maximum / dt).clamp_min(0.) * apply)[:, None, None] * up
    return transport, rate


def _damp_stalled_shape_rates(scene, start, position, velocity, soft, loaded, mass, dt, *, near_stall=False):
    """Dissipate unresolved shape rates when the energy guard rejects all movement."""
    before = start.x[:, :len(mass)]
    if near_stall:
        pose_travel = (position - before).norm(dim=-1).amax(-1)
        endpoint_travel = dt * velocity.norm(dim=-1).amax(-1)
        stalled = (endpoint_travel > 1e-6) & (pose_travel < .005 * endpoint_travel)
    else:
        stalled = (position == before).all((-1, -2))
    if not bool(stalled.any()):
        return velocity
    free = ~_shell_contact_vertices(scene, soft, loaded)[:, :len(mass)] & stalled[:, None]
    weights = mass * free
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)
    center = (position * weights[..., None]).sum(1, keepdim=True)
    radius = position - center
    mean = (velocity * weights[..., None]).sum(1, keepdim=True)
    relative = velocity - mean
    moment = radius.transpose(-1, -2) @ (radius * weights[..., None])
    trace = moment.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, device=position.device, dtype=position.dtype)
    inertia = (trace + 1e-12)[:, None, None] * eye - moment
    spin = (torch.linalg.cross(radius, relative) * weights[..., None]).sum(1)
    angular = torch.linalg.solve_ex(inertia, spin[..., None])[0].transpose(-1, -2)
    deformation = relative - torch.linalg.cross(angular.expand_as(radius), radius)
    return velocity - (dt / (dt + 1. / 60.)) * deformation * free[..., None]


def bound_pinned_shell_energy(scene, start, trial, rates, contacts, force, dt):
    """Limit unexplained cloth energy growth under stationary edge clamps."""
    count = scene.metadata['particle_count']
    pins = scene.fixed_particle_ids
    if not count or not len(pins) or len(scene.tets):
        raise ValueError('Pinned shell energy requires shell particles and fixed boundary points')
    # This projection is for stationary clamps. Moving pins need their own
    # work contribution and retain the unrestricted learned update here.
    if not torch.equal(start.x[:, pins], trial.x[:, pins]):
        return trial, rates
    gravity = scene.gravity.reshape(-1, 3)[0]
    mass = scene.mass[:count]
    work = _moving_surface_work(scene, contacts, start, trial, dt)
    position, velocity = _bound_passive_energy(
        scene, start, trial.x[:, :count], rates[:, :count, :3], mass, gravity, force,
        moving_surface_work=work, pinned_dt=dt)
    x = torch.cat((position, trial.x[:, count:]), 1)
    v = torch.cat((velocity, rates[:, :count, 3:]), -1)
    return State(x, trial.q, trial.v, trial.omega, trial.history), torch.cat((v, rates[:, count:]), 1)


def _box_is_held(scene, state, rigid, owner):
    from .actuated_response import actuated_nodes

    driven = (rigid.owners == owner).any(-1) & actuated_nodes(scene)[rigid.owners].any(-1)
    rigid_depth = rigid.geometry(scene, state)[-1] - rigid.physical_margin
    return bool(((rigid_depth >= -.001) & driven & (rigid.material > 0.)).any())


def shell_receives_free_payload(scene, state, contacts, owner):
    soft = contacts.soft
    payload = (soft.ports.owners[:, 0] == owner) & (contacts.soft_material.stiffness > 0.)
    if not bool(payload.any()) or _box_is_held(scene, state, contacts.rigid, owner):
        return False
    compression = soft.geometry(state, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    loaded = (compression > 0.) & payload
    if soft.mesh_force_filter is not None:
        loaded = loaded & soft.mesh_force_filter(state, scene.body_com)
    return bool(loaded.any())


def _swept_payload_compression(incoming, outgoing):
    """Integrate positive linear compression over one normalized interval."""
    travel = outgoing - incoming
    enter = torch.where(incoming >= 0., 0., (-incoming / travel.clamp_min(1e-20)).clamp(0., 1.))
    leave = torch.where(outgoing >= 0., 1., (incoming / (-travel).clamp_min(1e-20)).clamp(0., 1.))
    coverage = (leave - enter).clamp_min(0.)
    return .5 * (incoming.clamp_min(0.) + outgoing.clamp_min(0.)) * coverage, coverage


def dissipate_rigid_shell_contact(scene, start, trial, rates, contacts, owner, dt):
    """Apply the receiving shell's dashpot and Coulomb impulse at a loaded patch."""
    if _box_is_held(scene, start, contacts.rigid, owner):
        return trial, rates
    soft = contacts.soft
    material = contacts.soft_material
    gravity = scene.gravity.reshape(-1, 3)[0]
    normal = -soft.normal
    rows = (soft.ports.owners[:, 0] == owner) & (material.stiffness > 0.)
    include_sides = scene.metadata.get('dissipate_shell_cube_side_contact', False)
    if not include_sides:
        rows = rows & (normal @ -gravity > .75 * gravity.norm())
    if not bool(rows.any()):
        return trial, rates
    incoming_point, _, incoming_depth = soft.geometry(start, scene.body_com, jacobian=False)
    if include_sides:
        local = normal @ so3.matrix(start.q[0, owner])
        axis = local.abs().argmax(-1)
        sign = local.gather(1, axis[:, None])[:, 0] > 0.
        face = 2 * axis + sign
        patches = tuple(rows & (face == index) for index in face[rows].unique().tolist())
    else:
        patches = (rows,)
    resolve_patch_friction = scene.metadata.get('resolve_shell_payload_friction_patch')
    contact_load = torch.zeros_like(incoming_depth) if resolve_patch_friction else None
    swept = scene.metadata.get('swept_shell_payload_compression', False)
    if swept:
        initial = incoming_depth - soft.shape_margin
        if soft.mesh_force_filter is not None:
            initial = torch.where(soft.mesh_force_filter(start, scene.body_com), initial, initial.clamp_max(0.))
    for patch in patches:
        point, _, raw = soft.geometry(trial, scene.body_com, jacobian=False)
        contact_duration = None
        if swept:
            outgoing = raw - soft.shape_margin
            if soft.mesh_force_filter is not None:
                outgoing = torch.where(soft.mesh_force_filter(trial, scene.body_com), outgoing, outgoing.clamp_max(0.))
            compression, contact_duration = _swept_payload_compression(initial, outgoing)
            load = compression * material.stiffness * patch
        else:
            depth = torch.maximum(raw, incoming_depth) - soft.shape_margin
            if soft.mesh_force_filter is not None:
                patch = patch & soft.mesh_force_filter(trial, scene.body_com)
            load = depth.clamp_min(0.) * material.stiffness * patch
        if bool((load > 0.).any()):
            trial, rates = _dissipate_shell_contact_patch(
                scene, trial, rates, soft, material, normal, point, incoming_point, load, owner, dt,
                resolve_patch_friction=resolve_patch_friction, contact_duration=contact_duration)
            if contact_load is not None:
                contact_load = contact_load + load
    if contact_load is not None:
        trial, rates = _resolve_shell_payload_friction(
            scene, start, trial, rates, soft, material, contact_load, dt, resolve_patch_friction)
    return trial, rates


def _dissipate_shell_contact_patch(scene, trial, rates, soft, material, normal, point, incoming_point, load,
                                   owner, dt, *, resolve_patch_friction=None, contact_duration=None):
    row_weight = load / load.sum(-1, keepdim=True).clamp_min(1e-20)
    direction = (normal * row_weight[..., None]).sum(1)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    witness = (point[:, :, 0] * row_weight[..., None]).sum(1)
    lever = witness - trial.x[:, owner]
    count = scene.metadata['particle_count']
    barycentric = row_weight[..., None] * soft.ports.weights[:, 1, 1:]
    weights = rates.new_zeros((len(rates), count)).index_add(
        1, soft.corners.clamp_min(0).flatten(), barycentric.flatten(1))
    inverse_mass = torch.where(scene.movable[:count], scene.mass[:count].clamp_min(1e-20).reciprocal(), 0.)
    shell_mobility = (weights.square() * inverse_mass).sum(1)
    rotation = so3.matrix(trial.q[:, owner])
    inertia = rotation @ scene.inertia[owner] @ rotation.transpose(-1, -2)
    linear_mobility = scene.mass[owner].reciprocal() + shell_mobility
    damping_rows = material.damping * (load > 0.)
    if contact_duration is not None:
        damping_rows = damping_rows * contact_duration
    damping = dt * damping_rows.sum(-1, keepdim=True)
    body_continuation = (point[:, :, 0] - incoming_point[:, :, 0]) / dt
    shell_continuation = (point[:, :, 1] - incoming_point[:, :, 1]) / dt
    transport = ((body_continuation - shell_continuation) * row_weight[..., None]).sum(1)
    body_rate = rates[:, owner, :3] + torch.linalg.cross(rates[:, owner, 3:], lever)
    shell_rate = (rates[:, :count, :3] * weights[..., None]).sum(1)
    slip = torch.stack((transport, body_rate - shell_rate), 1)
    normal_speed = (slip * direction[:, None]).sum(-1)

    def mobility(axis):
        torque = torch.linalg.cross(lever[:, None].expand_as(axis), axis)
        angular_rate = torch.linalg.solve_ex(inertia, torque.transpose(-1, -2))[0].transpose(-1, -2)
        return linear_mobility[:, None] + (torque * angular_rate).sum(-1)

    normal_impulse = -normal_speed.clamp_max(0.) * damping / (
        1. + damping * mobility(direction[:, None]))
    impulse = normal_impulse[..., None] * direction[:, None]
    if resolve_patch_friction != 'both':
        kick_limit = dt * (load * material.friction).sum(-1, keepdim=True)
        tangent = slip - normal_speed[..., None] * direction[:, None]
        tangent_direction = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        friction = (tangent.norm(dim=-1) / mobility(tangent_direction)).minimum(kick_limit)
        if resolve_patch_friction == 'terminal':
            friction = friction * friction.new_tensor([1., 0.])
        elif resolve_patch_friction == 'transport':
            friction = friction * friction.new_tensor([0., 1.])
        impulse = impulse - friction[..., None] * tangent_direction
    angular = torch.linalg.solve_ex(inertia, torch.linalg.cross(lever[:, None].expand_as(impulse), impulse)
                                   .transpose(-1, -2))[0].transpose(-1, -2)
    shell_change = -weights[..., None, None] * inverse_mass[:, None, None] * impulse[:, None]
    owner_index = soft.corners.new_tensor([owner])
    rigid_change = impulse / scene.mass[owner]
    x = torch.cat((trial.x[:, :count] + .5 * dt * shell_change[:, :, 0], trial.x[:, count:]), 1)
    x = x.index_add(1, owner_index, .5 * dt * rigid_change[:, :1])
    pose = so3.multiply(so3.exp(.5 * dt * angular[:, 0]), trial.q[:, owner])
    q = trial.q.index_copy(1, owner_index, pose[:, None])
    v = torch.cat((rates[:, :count] + torch.nn.functional.pad(shell_change[:, :, 1], (0, 3)), rates[:, count:]), 1)
    v = v.index_add(1, owner_index, torch.cat((rigid_change[:, 1:], angular[:, 1:]), -1))
    return State(x, q, trial.v, trial.omega, trial.history), v


def _resolve_shell_payload_friction(scene, start, trial, rates, soft, material, load, dt, mode):
    """Share Coulomb impulses across individually loaded receiving witnesses."""
    limit = dt * load * material.friction
    selected = torch.where((limit > 0.).any(0))[0]
    if not len(selected):
        return trial, rates
    scene.metadata['resolved_shell_payload_friction_patches'] = 1 + scene.metadata.get(
        'resolved_shell_payload_friction_patches', 0)
    if len(selected) > 16:
        strength = limit[:, selected].amax(0)
        selected = selected[strength.topk(16).indices]
    tangents = _contact_tangent_axes(soft.normal[selected])
    lever = soft.geometry(trial, scene.body_com)[1][:, selected]
    rows = soft.ports.relative_jacobian(lever, rows=selected)
    tangent_rows = torch.einsum('rtd,brsdk->brtsk', tangents, rows)
    owners = soft.ports.owners[selected].clamp_min(0)
    bound = limit[:, selected]

    if mode != 'terminal':
        transport = (trial.x - start.x) / dt
        spin = so3.log(so3.multiply(trial.q, so3.conjugate(start.q))) / dt
        motion = State(trial.x, trial.q, transport, spin, trial.history)
        corrected = _project_contact_tangent_rates(scene, motion, owners, tangent_rows, bound)
        x = trial.x + .5 * dt * (corrected.v - transport)
        angular = .5 * dt * (corrected.omega - spin)
        q = so3.multiply(so3.exp(angular), trial.q)
        trial = State(x, q, trial.v, trial.omega, trial.history)
    if mode != 'transport':
        velocity = State(trial.x, trial.q, rates[..., :3], rates[..., 3:], trial.history)
        projected = _project_contact_tangent_rates(scene, velocity, owners, tangent_rows, bound)
        rates = torch.cat((projected.v, projected.omega), -1)
    return trial, rates


def project_pinned_shell_contact_rates(scene, state, contacts, owner, accepted, dt):
    """Damp closing and rocking at the separate loaded witnesses of a released box."""
    if _box_is_held(scene, state, contacts.rigid, owner):
        return state
    soft = contacts.soft
    material = contacts.soft_material
    up = -scene.gravity.reshape(-1, 3)[0]
    bottom = ((soft.ports.owners[:, 0] == owner) & ((-soft.normal @ up) > .75 * up.norm())
              & (material.stiffness > 0.) & (material.damping > 0.))
    depth = soft.geometry(state, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    if soft.mesh_force_filter is not None:
        bottom = bottom & soft.mesh_force_filter(state, scene.body_com)
    loaded = bottom & (depth > 0.) & accepted[:, None]
    selected = torch.where(loaded.any(0))[0]
    if not len(selected):
        return state
    if len(selected) > 16:
        load = (depth[:, selected] * material.stiffness[selected]).masked_fill(~loaded[:, selected], 0.)
        selected = selected[load.amax(0).topk(16).indices]

    full_rows = selected + contacts.rigid_count
    owners = contacts.owners[full_rows].clamp_min(0)
    rows = contacts.normal_jacobian(scene, state)[:, full_rows] * loaded[:, selected, None, None]
    return _project_normal_contact_rates(scene, state, owners, rows, (dt * material.damping[selected]).reciprocal())


def project_shell_contact_rates(scene, state, contacts, accepted, dt, *, tangent_only=False, contact_start=None):
    """Damp the accepted relative normal rate of a shell against driven surfaces."""
    from .actuated_response import actuated_nodes

    soft = contacts.soft
    owners = soft.ports.owners
    material = contacts.soft_material
    shell = (owners[:, 1:] >= 0) & (scene.kind[owners[:, 1:].clamp_min(0)] == 1)
    eligible = actuated_nodes(scene)[owners[:, 0]] & shell.any(-1) & (material.damping > 0.)
    if not bool(eligible.any()):
        return state
    depth = soft.geometry(state, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    loaded = (depth >= 0.) & eligible & accepted[:, None]
    if soft.mesh_force_filter is not None:
        loaded = loaded & soft.mesh_force_filter(state, scene.body_com)
    compression = depth.clamp_min(0.) * loaded
    friction_loaded = loaded
    witness_state = state
    swept_pressures = None
    if contact_start is not None and scene.metadata.get('swept_shell_grasp_friction', False):
        initial = soft.geometry(contact_start, scene.body_com, jacobian=False)[-1] - soft.shape_margin
        initially_loaded = (initial > 0.) & eligible & accepted[:, None]
        if soft.mesh_force_filter is not None:
            initially_loaded = initially_loaded & soft.mesh_force_filter(contact_start, scene.body_com)
        first = torch.where(initially_loaded, initial, initial.clamp_max(0.))
        last = torch.where(loaded, depth, depth.clamp_max(0.))
        travel = last - first
        enter = torch.where(first > 0., 0., (-first / travel.clamp_min(1e-20)).clamp(0., 1.))
        leave = torch.where(last > 0., 1., (first / (-travel).clamp_min(1e-20)).clamp(0., 1.))
        compression = .5 * (first.clamp_min(0.) + last.clamp_min(0.)) * (leave - enter).clamp_min(0.)
        friction_loaded = compression > 0.
        swept_pressures = first, travel, enter, leave
        witness_state = contact_start
    elif contact_start is not None and scene.metadata.get('integrate_shell_grasp_friction', False):
        initial = soft.geometry(contact_start, scene.body_com, jacobian=False)[-1] - soft.shape_margin
        close = (depth >= -.00025) & eligible & accepted[:, None]
        if soft.mesh_force_filter is not None:
            close = close & soft.mesh_force_filter(contact_start, scene.body_com)
        # Integrate the compressive load while the same witnesses stay
        # close. Separation still releases the tangential impulse.
        compression = .5 * (compression + initial.clamp_min(0.) * close)
        friction_loaded = compression > 0.
    selected = torch.where((loaded | friction_loaded).any(0))[0]
    if not len(selected):
        return state
    if len(selected) > 32:
        force = compression[:, selected] * material.stiffness[selected]
        selected = selected[force.amax(0).topk(32).indices]
    selected_owners = owners[selected].clamp_min(0)
    movable = scene.kind == 1
    result = state
    use_normal_impulse = scene.metadata.get('use_shell_grasp_normal_impulse', False)
    normal_impulse = None
    if not tangent_only or use_normal_impulse:
        rows = contacts.normal_jacobian(scene, state)[:, contacts.rigid_count + selected]
        rows = rows * loaded[:, selected, None, None]
        compliance = (dt * material.damping[selected]).reciprocal()
        projected, normal_impulse = _normal_contact_projection(
            scene, state, selected_owners, rows, compliance, movable_mask=movable)
        if not tangent_only:
            result = projected
    if not scene.metadata.get('project_shell_contact_friction', False):
        return result
    normal = soft.normal[selected]
    driver = selected_owners[:, 0]
    opposed = ((normal @ normal.T) < -.65) & (driver[:, None] != driver)
    if swept_pressures is None:
        grip = (friction_loaded[:, selected, None] & friction_loaded[:, None, selected] & opposed).any(-1)
        grip_compression = compression[:, selected] * grip
    else:
        first, travel, enter, leave = (value[:, selected] for value in swept_pressures)
        beginning = torch.maximum(enter[..., None], enter[:, None])
        end = torch.minimum(leave[..., None], leave[:, None])
        # Integrate a row's compression only during simultaneous load at
        # an opposing witness. A closing and a released pad can overlap.
        interval = (end - beginning).clamp_min(0.)
        incoming = (first[..., None] + travel[..., None] * beginning).clamp_min(0.)
        outgoing = (first[..., None] + travel[..., None] * end).clamp_min(0.)
        grip_compression = (.5 * (incoming + outgoing) * interval * opposed).amax(-1)
    if use_normal_impulse:
        available_normal = dt * material.stiffness[selected] * grip_compression
        loaded_rows = loaded[:, selected] & (depth[:, selected] > 0.)
        retained_grip = loaded_rows & (loaded_rows[:, None] & opposed).any(-1)
        available_normal = available_normal + normal_impulse * retained_grip
        budget = material.friction[selected] * available_normal
    else:
        budget = dt * material.friction[selected] * material.stiffness[selected] * grip_compression
    if not bool((budget > 0.).any()):
        return result

    axes = _contact_tangent_axes(normal)
    jacobian = soft.geometry(witness_state, scene.body_com)[1][:, selected]
    jacobian = soft.ports.relative_jacobian(jacobian, rows=selected)
    tangents = torch.einsum('rtd,brsdk->brtsk', axes, jacobian)
    sweep = so3.rotate(witness_state.q[:, driver], soft.body_local_velocity[selected])
    carrier_speed = torch.einsum('rtd,brd->brt', axes, sweep)
    pair_blend = scene.metadata.get('paired_shell_tangent_traction', 0.) if tangent_only else 0.
    if pair_blend:
        from .shell_tangent_mobility import paired_jaw_traction

        jaws = (driver[:, None] == scene.soft_jaw_drive_owners).any(-1)
        jaw_pairs = opposed & jaws[:, None] & jaws[None]
        change = paired_jaw_traction(
            scene, result, selected_owners, tangents, budget, carrier_speed,
            jaw_pairs, soft.ports.weights[selected, 1, 1:], pair_blend, _contact_tangent_impulses)
        if change is not None:
            velocity = result.v + torch.nn.functional.pad(change, (0, 0, 0, scene.n - change.shape[1]))
            return State(result.x, result.q, velocity, result.omega, result.history)
    return _project_contact_tangent_rates(scene, result, selected_owners, tangents, budget,
                                          movable=movable, carrier_speed=carrier_speed,
                                          spread=(scene.metadata.get('shell_tangent_transport_spread', 0.)
                                                  if tangent_only else 0.))


def project_shell_contact_transport(scene, start, trial, contacts, accepted, dt):
    """Apply the same loaded Coulomb bound to the actual physical displacement."""
    velocity = (trial.x - start.x) / dt
    angular = so3.log(so3.multiply(trial.q, so3.conjugate(start.q))) / dt
    transport = State(trial.x, trial.q, velocity, angular, trial.history)
    projected = project_shell_contact_rates(scene, transport, contacts, accepted, dt,
                                            tangent_only=True, contact_start=start)
    if projected is transport:
        return trial
    correction = limit_vector(dt * (projected.v - velocity), .25 * scene.geometry_oracle.motion_budget)
    return State(trial.x + correction, trial.q, trial.v, trial.omega, trial.history)


def retains_coarse_shell_grasp(scene, start, trial):
    """Require real opposing pad loads before committing a coarse grasp step."""
    contacts = scene.candidates
    soft = contacts.soft
    owners = soft.ports.owners[:, 0]
    jaws = owners[None] == scene.soft_jaw_drive_owners[:, None]

    def peak(state):
        depth = soft.geometry(state, scene.body_com, jacobian=False)[-1] - soft.shape_margin
        load = depth.clamp_min(0.) * contacts.soft_material.stiffness
        if soft.mesh_force_filter is not None:
            load = load * soft.mesh_force_filter(state, scene.body_com)
        if not load.shape[-1]:
            return load.new_zeros((len(state.x), 2))
        return (load[:, None] * jaws).amax(-1)

    before, after = peak(start), peak(trial)
    return bool(((before > 0.) & (after >= .25 * before)).all())


def balance_shell_jaw_pressure(scene, trial, contacts, maximum_shift):
    """Reduce opposing pressure imbalance within a real, shared shell patch."""
    soft = contacts.soft
    jaws = scene.soft_jaw_drive_owners
    point, _, depth = soft.geometry(trial, scene.body_com, jacobian=False)
    depth = depth[0] - soft.shape_margin
    owner = soft.ports.owners[:, 0]
    shell = scene.kind[soft.corners.clamp_min(0)] == 1
    search = .001
    stationary_search = scene.metadata.get('quiet_shell_jaw_pressure_search_m')
    if stationary_search is not None:
        travel = trial.v[:, jaws].norm(dim=-1) + scene.body_radius[jaws] * trial.omega[:, jaws].norm(dim=-1)
        receiving = scene.metadata.get('quiet_shell_jaw_pressure_receiving_only', False)
        quiet = bool((travel <= .025).all())
        if quiet and (not receiving or shell_receives_free_payload(
                scene, trial, contacts, scene.metadata['passive_support_momentum_owner'])):
            search = stationary_search
    nearby = (depth > -search) & (contacts.soft_material.stiffness > 0.) & (shell & (soft.corners >= 0)).any(-1)
    if soft.mesh_force_filter is not None:
        nearby = nearby & soft.mesh_force_filter(trial, scene.body_com)[0]
    left = torch.where(nearby & (owner == jaws[0]))[0]
    right = torch.where(nearby & (owner == jaws[1]))[0]
    if not len(left) or not len(right):
        return trial

    # Opposing rows must touch a common material neighborhood. A row on a
    # different panel across the tool cannot support a correction here.
    left_corners, right_corners = soft.corners[left], soft.corners[right]
    shared = ((left_corners[:, None, :, None] == right_corners[None, :, None, :])
              & (left_corners[:, None, :, None] >= 0)).any(dim=(-2, -1))
    opposed = (soft.normal[left] @ soft.normal[right].T) < -.75
    close = (point[0, left, 1, None] - point[0, right, 1][None]).norm(dim=-1) < .012
    maximum = torch.maximum(depth[left, None], depth[right][None, :])
    score = maximum.masked_fill(~(shared & opposed & close), -torch.inf)
    if not bool((score > 0.).any()):
        return trial
    row = score.argmax()
    pair = torch.stack((left[row // len(right)], right[row % len(right)]))
    before = depth[pair]
    direction = torch.nn.functional.normalize(soft.normal[pair[0]] - soft.normal[pair[1]], dim=-1)
    shift = (.5 * (before[0] - before[1])).clamp(-maximum_shift, maximum_shift) * direction
    nodes = soft.corners[pair].flatten().unique()
    nodes = nodes[nodes >= 0]
    nodes = nodes[scene.movable[nodes] & (scene.kind[nodes] == 1)]
    if not len(nodes):
        return trial
    positions = trial.x.index_add(1, nodes, shift[None, None].expand(1, len(nodes), 3))
    candidate = State(positions, trial.q, trial.v, trial.omega, trial.history)
    after = soft.geometry(candidate, scene.body_com, jacobian=False)[-1][0] - soft.shape_margin
    if bool((after[pair].amax() < before.amax()) & (after[pair].amin() >= before.amin())
            & (after[nearby].amax() <= depth[nearby].amax())):
        return candidate
    return trial


def clear_initial_robot_shell_overlap(scene, state, limit):
    """Reduce initial robot overlap using the same live witnesses as a step."""
    from .actuated_response import actuated_nodes
    from .inertial_motion_readout import separate_contacts
    from .mixed_contact_system import path_feasible
    from .surface_joint_system import inverse_mass

    oracle = scene.geometry_oracle
    driven = actuated_nodes(scene)

    def witnesses(position):
        contacts = oracle.query(position)
        rows = torch.arange(len(contacts.soft.normal), device=position.x.device) + contacts.rigid_count
        robot = driven[contacts.soft.ports.owners[:, 0]]
        overlap = (contacts.depth(scene, position) - contacts.physical_margin).clamp_min(0.)
        return contacts, rows[robot], overlap

    trial = state
    contacts, rows, overlap = witnesses(trial)
    peak = overlap[:, rows].amax() if len(rows) else state.x.new_zeros(())
    initial_peak = peak
    for _ in range(4):
        if not bool(peak > limit):
            break
        bound = overlap + 1e-7
        bound[:, rows] = limit
        mobility = inverse_mass(scene, trial) * (scene.kind == 1)[None, :, None, None]
        proposal = separate_contacts(scene, trial, contacts, overlap, bound, mobility, coupled_iterations=48)
        proposal = State(proposal.x, proposal.q, trial.v, trial.omega, trial.history)
        if not bool((path_feasible(scene, state, proposal) & oracle.motion(state, proposal)[0]).all()):
            break
        if hasattr(contacts, 'self_snapshot'):
            from .self_contact_repair import bounded_path
            count = scene.metadata['particle_count']
            if not bool(bounded_path(contacts.self_snapshot, proposal.x[0, :count], scene.rest_x[:count], scene.length)):
                break
        fresh, fresh_rows, fresh_overlap = witnesses(proposal)
        after = fresh_overlap[:, fresh_rows].amax() if len(fresh_rows) else peak.new_zeros(())
        if not bool(after < peak):
            break
        trial, contacts, rows, overlap, peak = proposal, fresh, fresh_rows, fresh_overlap, after
    displacement = (trial.x - state.x).norm(dim=-1)
    result = dict(initial_depth_m=float(initial_peak), final_depth_m=float(peak),
                  maximum_particle_shift_m=float(displacement[:, :scene.metadata['particle_count']].amax()))
    return trial, result


def needs_finer_shell_impact_step(scene, state, dt):
    """Subdivide a fast free-payload approach to the shell's physical surface."""
    limit = scene.metadata['shell_impact_travel_m']
    if dt <= scene.metadata['shell_impact_minimum_dt'] + 1e-12:
        return False
    contacts = scene.candidates
    owner = scene.metadata.get('shell_impact_payload_owner')
    if owner is None:
        owner = scene.metadata['passive_support_momentum_owner']
    soft = contacts.soft
    selected = torch.where((soft.ports.owners[:, 0] == owner)
                           & (contacts.soft_material.stiffness > 0.))[0]
    if not len(selected) or _box_is_held(scene, state, contacts.rigid, owner):
        return False
    return _soft_contact_travel_requires_refinement(scene, state, soft, selected, dt, limit)


def needs_finer_shell_grasp_step(scene, state, dt):
    """Refine large approaching motion at a driven shell contact."""
    from .actuated_response import actuated_nodes

    if dt <= 1. / 120. + 1e-12:
        return False
    contacts = scene.candidates
    soft = contacts.soft
    selected = torch.where(actuated_nodes(scene)[soft.ports.owners[:, 0]]
                           & (contacts.soft_material.stiffness > 0.))[0]
    if not len(selected):
        return False
    return _soft_contact_travel_requires_refinement(
        scene, state, soft, selected, dt, scene.metadata['finer_shell_grasp_travel_m'])


def _soft_contact_travel_requires_refinement(scene, state, soft, selected, dt, limit):
    points, _, depth = soft.geometry(state, scene.body_com, jacobian=False)
    material_rate = (state.v[:, soft.ports.ids[selected, 1:]]
                     * soft.ports.weights[selected, 1, 1:, None]).sum(-2)
    owner = soft.ports.owners[selected, 0]
    lever = points[:, selected, 0] - state.x[:, owner]
    surface_rate = state.v[:, owner] + torch.linalg.cross(state.omega[:, owner], lever)
    surface_rate = surface_rate + so3.rotate(state.q[:, owner], soft.body_local_velocity[selected])
    travel = ((surface_rate - material_rate) * soft.normal[selected]).sum(-1) * dt
    physical_gap = soft.shape_margin[selected] - depth[:, selected]
    return bool(((travel > limit) & (travel >= physical_gap)).any())


def _project_normal_contact_rates(scene, state, owners, rows, compliance=None, *, movable_mask=None):
    return _normal_contact_projection(scene, state, owners, rows, compliance, movable_mask=movable_mask)[0]


def _normal_contact_projection(scene, state, owners, rows, compliance=None, *, movable_mask=None):
    rates = torch.cat((state.v, state.omega), -1)
    closing = -(rows * rates[:, owners]).sum((-1, -2))
    change, impulse = _solve_normal_contact_projection(
        scene, state, owners, rows, closing, compliance, movable_mask=movable_mask)
    projected = rates + change
    return State(state.x, state.q, projected[..., :3], projected[..., 3:], state.history), impulse


def _solve_normal_contact_projection(scene, state, owners, rows, closing, compliance=None, *, movable_mask=None):
    from .inertial_motion_readout import unilateral_impulse
    from .surface_joint_system import inverse_mass

    directions = (inverse_mass(scene, state)[:, owners] @ rows[..., None])[..., 0]
    if movable_mask is not None:
        directions = directions * movable_mask[owners][None, :, :, None]
    same_owner = (owners[:, None, :, None] == owners[None, :, None, :]).to(rows)
    gram = torch.einsum('brik,bsjk,rsij->brs', rows, directions, same_owner)
    system = gram if compliance is None else gram + torch.diag_embed(compliance)
    scale = system.diagonal(dim1=-2, dim2=-1).clamp_min(1e-20).rsqrt()
    impulses = unilateral_impulse(
        system * scale[..., None] * scale[:, None, :], closing * scale,
        fused=getattr(scene, 'compiled_response_kernels', False),
    ) * scale
    # Limit the approximate iterate by the actual mass-metric energy change.
    closing_work = (closing * impulses).sum(-1).clamp_min(0.)
    quadratic = (impulses * (gram @ impulses[..., None])[..., 0]).sum(-1).clamp_min(1e-20)
    impulses = impulses * (closing_work / quadratic).clamp_max(1.)[:, None]
    shift = (directions * impulses[..., None, None]).flatten(1, 2)
    work = state.x.new_zeros(*state.x.shape[:2], 6)
    return work.index_add(1, owners.flatten(), shift), impulses


def damp_pinned_shell_material(scene, start, trial, rates, dt, *, material_start=None, transport=True):
    """Limit unresolved material strain rates using prescribed edge rates when present."""
    from .material_damping import damping_system

    pins = scene.fixed_particle_ids
    if material_start is None:
        if not torch.equal(start.x[:, pins], trial.x[:, pins]):
            return trial, rates
        material_start = start
        terminal_rate = rates[..., :3]
    else:
        pin_rate = (trial.x[:, pins] - material_start.x[:, pins]) / dt
        terminal_rate = rates[..., :3].index_copy(1, pins, pin_rate)
    _, _, terms = damping_system(scene, trial.x, material_start.x, dt, terms_only=True)
    inverse_mass = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)
    velocity = (torch.stack(((trial.x - material_start.x) / dt, terminal_rate), 1)
                if transport else terminal_rate[:, None])
    change = torch.zeros_like(velocity)
    counts = inverse_mass.new_zeros(len(inverse_mass))
    for term in terms:
        inv = inverse_mass[term.ids]
        jacobian = term.jacobian[..., :3]
        mobility = (jacobian.square().sum(-1) * inv[:, None]).sum(-1)
        coefficient = dt**2 * term.weight
        response = coefficient / (1. + coefficient * mobility)
        strain_rates = torch.einsum('brcsi,btrsi->btrc', jacobian, velocity[:, :, term.ids])
        damped = -torch.einsum('brcsi,btrc->btrsi', jacobian, strain_rates * response[:, None])
        local = inv[..., None] * damped
        ids = term.ids.flatten()
        change = change.index_add(2, ids, local.flatten(2, 3))
        count = (term.weight[0] > 0.).sum(-1).to(counts)
        counts = counts.index_add(0, ids, count[:, None].expand_as(inv).flatten())
    change = change / counts.clamp_min(1.)[:, None]
    x = trial.x + .5 * dt * change[:, 0] if transport else trial.x
    rates = torch.cat((rates[..., :3] + change[:, -1], rates[..., 3:]), -1)
    return State(x, trial.q, trial.v, trial.omega, trial.history), rates


def balance_free_shell_payload(scene, start, trial, rates, contacts, owner, force, dt):
    """Keep contacting free payload and shell total linear momentum consistent."""
    count = scene.metadata['particle_count']
    if len(scene.fixed_particle_ids) or not count:
        raise ValueError('The free shell and payload cannot contain fixed material points')
    soft, rigid = contacts.soft, contacts.rigid
    soft_owner = soft.ports.owners[:, 0]
    soft_gap = soft.geometry(start, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    soft_present = (soft_gap >= -.001) & (contacts.soft_material.stiffness > 0.)
    if not bool((soft_present & (soft_owner == owner)).any()):
        return trial, rates
    rigid_gap = rigid.geometry(scene, start)[-1] - rigid.physical_margin
    rigid_present = ((rigid_gap >= -.001) & (rigid.owners == owner).any(-1) & (rigid.material > 0.))
    if bool((soft_present & (soft_owner != owner)).any() | rigid_present.any()):
        return trial, rates
    nodes = torch.cat((torch.arange(count,device=scene.device), soft_owner.new_tensor([owner])))
    masses = scene.mass[nodes]
    weights = masses / masses.sum()
    linear = (start.v[:, nodes] * weights[:, None]).sum(1)
    acceleration = scene.gravity.reshape(-1, 3)[0]
    if force is not None:
        acceleration = acceleration + force[:, nodes].sum(1) / masses.sum()
    transport = (trial.x[:, nodes] - start.x[:, nodes]) / dt
    drift = linear + .5 * dt * acceleration - (transport * weights[:, None]).sum(1)
    impulse_rate = linear + dt * acceleration - (rates[:, nodes, :3] * weights[:, None]).sum(1)
    rest_x = trial.x.index_add(1, nodes, (dt * drift[:, None]).expand(-1, len(nodes), -1))
    velocity = torch.nn.functional.pad(impulse_rate[:, None], (0, 3)).expand(-1, len(nodes), -1)
    return State(rest_x, trial.q, trial.v, trial.omega, trial.history), rates.index_add(1, nodes, velocity)


def _moving_surface_work(scene, contacts, start, trial, dt, *, drive=None):
    """Bound actuator work by actual normal loads and Coulomb traction."""
    soft = contacts.soft
    initial, _, depth_before = soft.geometry(start, scene.body_com, jacobian=False)
    final, _, depth_after = soft.geometry(trial, scene.body_com, jacobian=False)
    physical_work = drive is not None and scene.metadata.get('physical_shell_contact_work', False)
    if physical_work:
        depth_before = depth_before - soft.shape_margin
        depth_after = depth_after - soft.shape_margin
    owner = soft.ports.owners[:, 0]
    moving = scene.movable[owner]
    material = contacts.soft_material
    if soft.mesh_force_filter is not None:
        depth_before = depth_before * soft.mesh_force_filter(start, scene.body_com)
        depth_after = depth_after * soft.mesh_force_filter(trial, scene.body_com)
    compression_before = depth_before.clamp_min(0.)
    compression_after = depth_after.clamp_min(0.)
    maximum_compression = torch.maximum(compression_before, compression_after)
    relative_motion = (final[:, :, 1] - initial[:, :, 1]) - (final[:, :, 0] - initial[:, :, 0])
    closure = -(relative_motion * soft.normal).sum(-1)
    load = material.stiffness * maximum_compression + material.damping * closure.clamp_min(0.) / dt
    load = load * (maximum_compression > 0.)
    body_motion = final[:, :, 0] - initial[:, :, 0]
    body_motion = body_motion - dt * so3.rotate(start.q[:, soft.ports.ids[:, 0]], soft.body_local_velocity[None])
    normal_motion = (body_motion * soft.normal).sum(-1)
    tangent_motion = body_motion - normal_motion[..., None] * soft.normal
    moving_work = load * (normal_motion.clamp_min(0.) + material.friction * tangent_motion.norm(dim=-1))
    stored_change = .5 * material.stiffness * (
        compression_before.square() - compression_after.square())
    if drive is None:
        return ((moving_work + stored_change.clamp_min(0.)) * moving).sum(-1, keepdim=True)
    positive = (moving_work * moving).sum(-1, keepdim=True)
    packet, value = drive
    plan = packet['plan']
    loaded_body = (maximum_compression > 0.) & moving
    active_through_joint = plan['surface_load_influence'][:, owner]
    affected = (loaded_body[:, None] & active_through_joint).any(-1)
    # Fold mimic coordinates back into their driven source.
    affected = torch.zeros_like(affected, dtype=torch.long).index_add(1, plan['source'], affected.long()) > 0
    displacement = value - packet['position']
    effort = (packet['stiffness'] * (packet['target'] - .5 * (packet['position'] + value))
              + packet['damping'] * (packet['target_rate'] - displacement / dt) + packet['effort'])
    motor_work = ((effort * displacement).clamp_min(0.) * affected * plan['driven']).sum(-1, keepdim=True)
    # Contact work can also come from a free payload. Debit each active
    # rigid body once, even if several surface witnesses touch it.
    loaded_nodes = torch.zeros_like(start.x[..., 0], dtype=torch.int32).scatter_reduce(
        1, owner[None].expand_as(loaded_body), loaded_body.to(torch.int32), reduce='amax').bool()
    contact_bodies = torch.where(loaded_nodes.any(0))[0]
    before = start.v[:, contact_bodies]
    after = (trial.x[:, contact_bodies] - start.x[:, contact_bodies]) / dt
    orientation = start.q[:, contact_bodies]
    rotation = so3.matrix(orientation)
    after_spin = so3.log(so3.multiply(trial.q[:, contact_bodies], so3.conjugate(orientation))) / dt
    inertia = rotation @ scene.inertia[contact_bodies] @ rotation.transpose(-1, -2)
    linear_release = scene.mass[contact_bodies] * (before.square().sum(-1) - after.square().sum(-1))
    old_spin = start.omega[:, contact_bodies]
    old_angular = (old_spin * (inertia @ old_spin[..., None])[..., 0]).sum(-1)
    new_angular = (after_spin * (inertia @ after_spin[..., None])[..., 0]).sum(-1)
    body_release = .5 * ((linear_release + old_angular - new_angular).clamp_min(0.) *
                         loaded_nodes[:, contact_bodies]).sum(-1, keepdim=True)
    positive = positive.minimum(motor_work + body_release)
    if not physical_work:
        return positive + (stored_change.clamp_min(0.) * moving).sum(-1, keepdim=True)
    # Contact witnesses can exchange compression as the cloth slides. Credit
    # only the decrease in stored energy across the whole moving body patch.
    released = torch.zeros_like(start.x[..., 0]).index_add(1, owner, stored_change * moving)
    return positive + released.clamp_min(0.).sum(-1, keepdim=True)


def _shell_elastic_energy(scene, poses, *, patch=None, components=False):
    faces = slice(None) if patch is None else torch.isin(scene.triangles, patch).any(-1)
    local = poses[:, :, scene.triangles[faces]]
    deformation = (local[..., 1:, :] - local[..., :1, :]).transpose(-1, -2) @ scene.tri_Dm[faces]
    first, last = deformation.unbind(-1)
    area_ratio = torch.linalg.cross(first, last).norm(dim=-1)
    stretch_energy = .5 * (first.square().sum(-1) + last.square().sum(-1) - 2.)
    mu = scene.tri_material[faces, 0]
    lam = scene.tri_material[faces, :2].sum(-1)
    membrane = ((mu * stretch_energy + .5 * lam * (area_ratio - 1.).square()
                 - mu * (area_ratio - 1.)) * scene.tri_area[faces]).sum(-1)
    bending = scene.bending_indices
    if patch is not None:
        bending = bending[torch.isin(scene.bend_edges[bending], patch).any(-1)]
    if len(bending):
        from .bending_angle import difference
        from .material_damping import dihedral

        hinges = scene.bend_edges[bending]
        angles = dihedral(poses[:, :, hinges].flatten(0, 1)).reshape(*poses.shape[:2], len(hinges))
        rotation = difference(scene, angles, scene.bend_angle[bending])
        stiffness = scene.bend_material[bending, 0] * scene.bend_length[bending]
        hinge = .5 * (stiffness * rotation.square()).sum(-1)
        return (membrane, hinge) if components else membrane + hinge
    return (membrane, torch.zeros_like(membrane)) if components else membrane


def _bound_passive_energy(scene, start, position, velocity, mass, gravity, force, *,
                          moving_surface_work=0., bulk=None, pinned_dt=None, movement_dt=None, step_dt=None):
    count = len(mass)
    before, initial_rate = start.x[:, :count], start.v[:, :count]
    factors = before.new_tensor([1., .5, .25, .125, .0625, .03125, 0.])
    anchor, anchor_rate = before, initial_rate
    if bulk is not None:
        transport, rate_change = bulk
        anchor = before + transport[:, None]
        anchor_rate = initial_rate + rate_change[:, None]
    external = mass[None, :, None] * gravity
    if force is not None:
        external = external + force[:, :count]

    def evaluate_proposals(scale_factors):
        poses = anchor[:, None] + (position - anchor)[:, None] * scale_factors[None, :, None, None]
        rates = anchor_rate[:, None] + (velocity - anchor_rate)[:, None] * scale_factors[None, :, None, None]
        if bulk is not None:
            # The unmodified state supplies the energy limit. The rays
            # themselves retain the previous gravity and support response.
            poses = torch.cat((poses, before[:, None]), 1)
            rates = torch.cat((rates, initial_rate[:, None]), 1)
        elastic = _shell_elastic_energy(scene, poses)
        kinetic = .5 * (rates.square() * mass[None, None, :, None]).sum((-1, -2))
        work = ((poses - before[:, None]) * external[:, None]).sum((-1, -2))
        return poses, rates, elastic - work, kinetic

    energy_dt = pinned_dt if pinned_dt is not None else movement_dt
    if energy_dt is not None:
        # Scale the allowance by the work of an acceleration over one step.
        tolerance = .5 * energy_dt**2 * (external.square().sum(-1) / mass.clamp_min(1e-20)).sum(-1, keepdim=True)
    else:
        tolerance = .10 * (mass * local_lengths(scene)[:count]).sum() * gravity.norm()
    cap_rates = pinned_dt is not None or getattr(scene, 'metadata', {}).get('bound_shell_endpoint_rates', False)
    if before.device.type == 'cpu' and not torch.is_grad_enabled():
        candidates = factors[:1] if bulk is not None else factors[::len(factors) - 1]
        poses, rates, potential, kinetic = evaluate_proposals(candidates)
        limit = (potential + kinetic)[:, -1:] + tolerance + moving_surface_work
        tested = potential if cap_rates else potential + kinetic
        if bool((tested[:, :1] <= limit).all()):
            factor = ((limit - potential[:, :1]).clamp_min(0.) /
                      kinetic[:, :1].clamp_min(1e-30)).clamp_max(1.).sqrt() if cap_rates else None
            return poses[:, 0], rates[:, 0] if factor is None else rates[:, 0] * factor[:, :, None]

    poses, rates, potential, kinetic = evaluate_proposals(factors)
    batch = torch.arange(len(poses), device=poses.device)
    if cap_rates:
        # Admit the position against the potential energy budget, then cap
        # kinetic energy in the independently learned endpoint rates.
        limit = (potential + kinetic)[:, -1:] + tolerance + moving_surface_work
        remaining = (limit - potential).clamp_min(0.)
        ratio = (remaining / kinetic.clamp_min(1e-30)).clamp_max(1.)
        # A fully spent energy budget yields exactly zero endpoint motion.
        # Use a finite backward at this saturated branch.
        positive = ratio > 0.
        scale = torch.where(positive, torch.where(positive, ratio, 1.).sqrt(), 0.)
        admitted = potential <= limit
        index = admitted.long().argmax(-1).clamp_max(len(factors) - 1)
        rate = rates[batch, index] * scale[batch, index, None, None]
    else:
        energy = potential + kinetic
        admitted = energy <= energy[:, -1:] + tolerance + moving_surface_work
        index = admitted.long().argmax(-1).clamp_max(len(factors) - 1)
        rate = rates[batch, index]
    accepted_position = poses[batch, index]
    reconciliation = scene.metadata.get('reconcile_blocked_shell_rates')
    if step_dt is not None and reconciliation:
        # When the energy guard rejects every material-motion ray, the
        # fallback advances only the admissible bulk carrier. Carry its
        # transport velocity forward, with any subsequent contact impulses
        # still resolved at the accepted geometry.
        blocked = index == len(factors) - 1
        transport_rate = (accepted_position - before) / step_dt
        reconciled = torch.lerp(rate, transport_rate, reconciliation)
        rate = torch.where(blocked[:, None, None], reconciled, rate)
    return accepted_position, rate


def loaded_driven_shell_vertices(scene, start, contacts, *, proximity=None):
    """Identify material vertices contributing to current driven contact."""
    from .actuated_response import actuated_nodes

    soft = contacts.soft
    owner = soft.ports.owners[:, 0]
    depth = soft.geometry(start, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    rings = scene.metadata.get('protected_shell_area_rings', 0)
    margin = (.00035 if rings else 0.) if proximity is None else proximity
    active = (depth > -margin) & (contacts.soft_material.stiffness > 0.) & actuated_nodes(scene)[owner]
    if soft.mesh_force_filter is not None:
        active = active & soft.mesh_force_filter(start, scene.body_com)
    protected = _shell_contact_vertices(scene, soft, active)
    faces = scene.triangles
    for _ in range(rings):
        incident = protected[:, faces].any(-1)
        marks = incident[..., None].expand(-1, -1, 3).flatten(1).to(torch.int32)
        protected = protected.to(torch.int32).scatter_reduce(
            1, faces.flatten()[None].expand_as(marks), marks, reduce='amax').bool()
    return protected


def _shell_contact_vertices(scene, soft, active):
    corners = soft.ports.ids[:, 1:]
    contributes = (soft.ports.weights[:, 1, 1:] > .05) & (scene.kind[corners] == 1)
    enabled = (active[..., None] & contributes).flatten(1)
    result = torch.zeros(len(active), scene.n, device=corners.device, dtype=torch.int32)
    return result.scatter_reduce(1, corners.flatten()[None].expand_as(enabled), enabled.to(result),
                                 reduce='amax').bool()


def limit_area_collapse(scene, trial, minimum_ratio, *, protected=None, reference=None):
    """Recover excessive local area loss by adjusting the mobile vertices."""
    faces = scene.triangles
    inv = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)[faces]
    if protected is not None:
        inv = inv * ~protected[:, faces]
    target = 2. * minimum_ratio * scene.tri_area
    bound = .14 * local_lengths(scene)[None, :, None]
    x = trial.x
    for _ in range(3):
        a, b, c = x[:, faces].unbind(2)
        edge, other = b - a, c - a
        normal = torch.linalg.cross(edge, other)
        area = normal.norm(dim=-1)
        deficit = (target - area).clamp_min(0.)
        active = deficit > 0.
        if not bool(active.any()):
            break
        unit = normal / area.clamp_min(1e-20)[..., None]
        first = torch.linalg.cross(other, unit)
        second = torch.linalg.cross(unit, edge)
        gradient = torch.stack((-first - second, first, second), 2)
        effective = (gradient.square().sum(-1) * inv).sum(-1).clamp_min(1e-20)
        correction = gradient * inv[..., None] * (deficit / effective)[..., None, None]
        update = torch.zeros_like(x).index_add(1, faces.flatten(), correction.flatten(1, 2))
        count = x.new_zeros(x.shape[:2]).index_add(1, faces.flatten(),
            (active[..., None] & (inv > 0.)).flatten(1).to(x.dtype))
        delta = limit_vector(update / count.amax(-1, keepdim=True).clamp_min(1.)[..., None], bound)
        proposal = x + delta
        if reference is not None:
            budget = .99 * scene.geometry_oracle.motion_budget
            limited = reference + limit_vector(proposal - reference, budget)
            proposal = torch.where((delta != 0.).any(-1, keepdim=True), limited, proposal)
        x = proposal
    return State(x, trial.q, trial.v, trial.omega, trial.history)


def repair_shell_path_area(scene, start, trial):
    """Restore projected area at the worst point of each endangered triangle's path."""
    from .mixed_contact_system import triangle_path_minimum

    faces = scene.triangles
    old = start.x[:, faces]
    inverse = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)[faces]
    x = trial.x
    for _ in range(4):
        new = x[:, faces]
        lowest, interval, normal, initial = triangle_path_minimum(old, new, witness=True)
        target = initial.minimum(.016 * (2 * scene.tri_area))
        deficit = (target - lowest).clamp_min(0.)
        active = (deficit > 0.) & (interval > 0.)
        if not bool(active.any()):
            break
        witness = torch.lerp(old, new, interval[..., None, None])
        a, b, c = witness.unbind(2)
        first = torch.linalg.cross(c - a, normal)
        last = torch.linalg.cross(normal, b - a)
        gradient = torch.stack((-first - last, first, last), 2) * interval[..., None, None]
        mobility = (gradient.square().sum(-1) * inverse).sum(-1)
        impulse = torch.where(active, deficit / mobility.clamp_min(1e-30), 0.)
        local = gradient * inverse[..., None] * impulse[..., None, None]
        ids = faces.flatten()
        correction = torch.zeros_like(x).index_add(1, ids, local.flatten(1, 2))
        degree = x.new_zeros(x.shape[:2]).index_add(
            1, ids, (active[..., None] & (inverse > 0.)).flatten(1).to(x.dtype))
        x = x + limit_vector(correction / degree.clamp_min(1.)[..., None],
                             .08 * local_lengths(scene)[None, :, None])
    return State(x, trial.q, trial.v, trial.omega, trial.history)
