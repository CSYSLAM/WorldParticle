"""CUDA projection for bounded edge and principal stretch of one shell."""
import torch
import warp as wp

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.func
def _limited(value: wp.vec3d, bound: wp.float64) -> wp.vec3d:
    length = wp.sqrt(wp.dot(value, value))
    return value * wp.min(wp.float64(1.), bound / wp.max(length, wp.float64(1e-20)))


@wp.func
def _two_position_bounds(
    proposal: wp.vec3d, before: wp.vec3d, anchor: wp.vec3d,
    travel: wp.float64, length: wp.float64,
) -> wp.vec3d:
    offset = anchor - before
    distance = wp.length(offset)
    direction = offset / wp.max(distance, wp.float64(1e-20))
    if distance > travel + length:
        return before + travel * direction
    edge_only = anchor + _limited(proposal - anchor, length)
    if wp.length(edge_only - before) <= travel:
        return edge_only
    travel_only = before + _limited(proposal - before, travel)
    if wp.length(travel_only - anchor) <= length:
        return travel_only
    axial = (distance * distance + travel * travel - length * length) / wp.max(
        wp.float64(2.) * distance, wp.float64(1e-20))
    center = before + axial * direction
    radius = wp.sqrt(wp.max(travel * travel - axial * axial, wp.float64(0.)))
    radial = proposal - center
    radial = radial - wp.dot(radial, direction) * direction
    radial_size = wp.length(radial)
    if radial_size > wp.float64(1e-20):
        return center + radius * (radial / radial_size)
    axis = int(0)
    for dimension in range(1, 3):
        if wp.abs(direction[dimension]) < wp.abs(direction[axis]):
            axis = dimension
    basis = wp.vec3d(wp.float64(0.))
    basis[axis] = wp.float64(1.)
    fallback = wp.cross(direction, basis)
    return center + radius * (fallback / wp.max(wp.length(fallback), wp.float64(1e-20)))


@wp.kernel
def _face_adjustment(
    x: wp.array(dtype=wp.vec3d), start: wp.array(dtype=wp.vec3d), faces: wp.array2d(dtype=wp.int64),
    rest_inverse: wp.array3d(dtype=wp.float64), inverse_mass: wp.array2d(dtype=wp.float64),
    target: wp.array(dtype=wp.float64), minimum_target: wp.array(dtype=wp.float64), enforce_minimum: wp.bool,
    single_corner_budget: wp.float64, adjustment: wp.array(dtype=wp.vec3d),
    active: wp.array(dtype=wp.int32), any_active: wp.array(dtype=wp.int32),
):
    face = wp.tid()
    first = x[faces[face, 1]] - x[faces[face, 0]]
    second = x[faces[face, 2]] - x[faces[face, 0]]
    r00, r01 = rest_inverse[face, 0, 0], rest_inverse[face, 0, 1]
    r10, r11 = rest_inverse[face, 1, 0], rest_inverse[face, 1, 1]
    d0 = first * r00 + second * r10
    d1 = first * r01 + second * r11
    a, b, c = wp.dot(d0, d0), wp.dot(d0, d1), wp.dot(d1, d1)
    difference = a - c
    largest = wp.float64(.5) * (a + c + wp.sqrt(difference * difference + wp.float64(4.) * (b * b)))
    stretch = wp.sqrt(wp.max(largest, wp.float64(0.)))
    excess = stretch - target[face]
    compressed = wp.float64(0.)
    deficit = wp.float64(0.)
    if enforce_minimum:
        compressed = wp.sqrt(wp.max(a * c - b * b, wp.float64(0.))) / wp.max(stretch, wp.float64(1e-20))
        deficit = minimum_target[face] - compressed
    active[face] = wp.int32(0)
    if excess > wp.float64(0.) or deficit > wp.float64(0.):
        active[face] = wp.int32(1)
        wp.atomic_max(any_active, 0, wp.int32(1))
        angle = wp.float64(.5) * wp.atan2(wp.float64(2.) * b, difference)
        cosine, sine = wp.cos(angle), wp.sin(angle)
        w1, w2 = r00 * cosine + r01 * sine, r10 * cosine + r11 * sine
        w0 = -(w1 + w2)
        m0, m1, m2 = inverse_mass[face, 0], inverse_mass[face, 1], inverse_mass[face, 2]
        effective = wp.max(w0 * w0 * m0 + w1 * w1 * m1 + w2 * w2 * m2, wp.float64(1e-20))
        local = (d0 * cosine + d1 * sine) / wp.max(stretch, wp.float64(1e-20))
        scale = wp.max(excess, wp.float64(0.)) / effective
        adjustment[face * 3] = -(w0 * m0 * scale) * local
        adjustment[face * 3 + 1] = -(w1 * m1 * scale) * local
        adjustment[face * 3 + 2] = -(w2 * m2 * scale) * local
        if excess > wp.float64(0.) and single_corner_budget > wp.float64(0.):
            movable_count = int(m0 > wp.float64(0.)) + int(m1 > wp.float64(0.)) + int(m2 > wp.float64(0.))
            if movable_count == 1:
                slot = int(0)
                weight = w0
                if m1 > wp.float64(0.):
                    slot, weight = 1, w1
                if m2 > wp.float64(0.):
                    slot, weight = 2, w2
                if wp.abs(weight) > wp.float64(1e-12):
                    vertex = faces[face, slot]
                    point = x[vertex]
                    anchor = point - local * (stretch / weight)
                    maximum = target[face] / wp.abs(weight)
                    position = _two_position_bounds(point, start[vertex], anchor, single_corner_budget, maximum)
                    adjustment[face * 3 + slot] = position - point
        if deficit > wp.float64(0.):
            s1, s2 = r01 * cosine - r00 * sine, r11 * cosine - r10 * sine
            s0 = -(s1 + s2)
            normal = (d1 * cosine - d0 * sine) / wp.max(compressed, wp.float64(1e-20))
            mobility = wp.max(s0 * s0 * m0 + s1 * s1 * m1 + s2 * s2 * m2, wp.float64(1e-20))
            scale = deficit / mobility
            adjustment[face * 3] += (s0 * m0 * scale) * normal
            adjustment[face * 3 + 1] += (s1 * m1 * scale) * normal
            adjustment[face * 3 + 2] += (s2 * m2 * scale) * normal


@wp.kernel
def _vertex_update(
    x: wp.array(dtype=wp.vec3d), start: wp.array(dtype=wp.vec3d),
    offsets: wp.array(dtype=wp.int64), adjacency: wp.array(dtype=wp.int64), movable: wp.array(dtype=wp.bool),
    inverse_mass: wp.array2d(dtype=wp.float64), adjustment: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
    any_active: wp.array(dtype=wp.int32), travel: wp.array(dtype=wp.float64), budget: wp.float64,
    output: wp.array(dtype=wp.vec3d),
):
    vertex = wp.tid()
    output[vertex] = x[vertex]
    if movable[vertex] and any_active[0] != wp.int32(0):
        step = wp.vec3d(wp.float64(0.))
        count = wp.int32(0)
        for neighbor in range(wp.int32(offsets[vertex]), wp.int32(offsets[vertex + 1])):
            slot = wp.int32(adjacency[neighbor])
            if active[slot // 3] != wp.int32(0) and inverse_mass[slot // 3, slot % 3] > wp.float64(0.):
                step += adjustment[slot]
                count += wp.int32(1)
        candidate = x[vertex] + _limited(step / wp.float64(wp.max(count, 1)), travel[vertex])
        if budget >= wp.float64(0.):
            candidate = start[vertex] + _limited(candidate - start[vertex], budget)
        output[vertex] = candidate


def bounded_stretch_sweeps(scene, position, start, faces, rest_inverse, inverse_mass, target, travel, sweeps, budget,
                           *, single_corner_budget=None, minimum_target=None):
    """Apply all sweeps in deterministic incident-face order without host readback."""
    plan = getattr(scene, '_warp_principal_stretch_plan', None)
    generation = getattr(scene, 'static_geometry_generation', 0)
    if plan is None or plan[0] != generation or plan[1] is not faces:
        corners = faces.flatten()
        adjacency = torch.argsort(corners, stable=True)
        counts = torch.bincount(corners, minlength=position.shape[1])
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
        plan = scene._warp_principal_stretch_plan = generation, faces, offsets, adjacency, {}
    _, _, offsets, adjacency, graphs = plan
    inputs = (position, start, faces, rest_inverse, inverse_mass, target, travel, scene.movable,
              offsets, adjacency, sweeps, budget, single_corner_budget, minimum_target)
    if (scene.metadata.get('warp_shell_principal_graph', False) and position.is_cuda and sweeps >= 3
            and not torch.cuda.is_current_stream_capturing()):
        key = (position.device, position.shape, sweeps, budget, single_corner_budget, minimum_target is not None)
        if key in graphs or len(graphs) < 8:
            return _replay_principal(scene, graphs, key, inputs)
    return _principal_sweeps(*inputs)


def _replay_principal(scene, graphs, key, inputs):
    # The face incidence is immutable for this topology. Refresh physical
    # inputs even when the caller supplies new views of the same state.
    dynamic_indices = (0, 1, 3, 4, 5, 6, 7) if inputs[-1] is None else (0, 1, 3, 4, 5, 6, 7, 13)
    entry = graphs.get(key)
    if entry is None:
        position = inputs[0]
        saved = list(inputs)
        for index in dynamic_indices:
            saved[index] = inputs[index].contiguous().clone()
        _principal_sweeps(*saved)
        current = torch.cuda.current_stream(position.device)
        stream = torch.cuda.Stream(device=position.device)
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(current)
        try:
            with torch.cuda.graph(graph, stream=stream):
                result = _principal_sweeps(*saved)
        except RuntimeError as error:
            scene.warp_shell_principal_graph_error = str(error)
            scene.metadata['warp_shell_principal_graph'] = False
        finally:
            current.wait_stream(stream)
        if not scene.metadata['warp_shell_principal_graph']:
            return _principal_sweeps(*inputs)
        graphs[key] = entry = saved, result, graph
    saved, result, graph = entry
    for index in dynamic_indices:
        saved[index].copy_(inputs[index])
    graph.replay()
    scene.warp_shell_principal_graph_replays = getattr(scene, 'warp_shell_principal_graph_replays', 0) + 1
    return result.clone()


def _principal_sweeps(position, start, faces, rest_inverse, inverse_mass, target, travel, movable,
                      offsets, adjacency, sweeps, budget, single_corner_budget, minimum_target):
    stream = wp.stream_from_torch(torch.cuda.current_stream(position.device)) if position.is_cuda else None
    device = str(position.device)
    target = target.reshape(-1).contiguous()
    buffers = (torch.empty_like(position), torch.empty_like(position))
    adjustments = position.new_empty((len(faces) * 3, 3))
    status = position.new_empty(len(faces), dtype=torch.int32)
    any_active = position.new_zeros(1, dtype=torch.int32)
    faces_wp = wp.from_torch(faces)
    adjust_wp = wp.from_torch(adjustments, dtype=wp.vec3d)
    status_wp = wp.from_torch(status)
    flag_wp = wp.from_torch(any_active)
    start_wp = wp.from_torch(start[0], dtype=wp.vec3d)
    mass_wp = wp.from_torch(inverse_mass)
    corner_travel = -1. if single_corner_budget is None else single_corner_budget
    floor = target if minimum_target is None else minimum_target.reshape(-1).contiguous()
    face_inputs = (start_wp, faces_wp, wp.from_torch(rest_inverse), mass_wp,
                   wp.from_torch(target), wp.from_torch(floor), minimum_target is not None,
                   corner_travel, adjust_wp, status_wp, flag_wp)
    vertex_inputs = (start_wp, wp.from_torch(offsets), wp.from_torch(adjacency),
                     wp.from_torch(movable), mass_wp, adjust_wp, status_wp, flag_wp,
                     wp.from_torch(travel.reshape(-1)), -1. if budget is None else .99 * budget)
    value = position
    for sweep in range(sweeps):
        any_active.zero_()
        source = wp.from_torch(value[0], dtype=wp.vec3d)
        output = buffers[sweep % 2]
        wp.launch(_face_adjustment, len(faces), (source, *face_inputs), device=device, stream=stream)
        wp.launch(_vertex_update, position.shape[1],
                  (source, *vertex_inputs, wp.from_torch(output[0], dtype=wp.vec3d)), device=device, stream=stream)
        value = output
    return value


@wp.kernel
def _edge_vertex_update(
    x: wp.array(dtype=wp.vec3d), edges: wp.array2d(dtype=wp.int64),
    offsets: wp.array(dtype=wp.int64), adjacency: wp.array(dtype=wp.int64),
    inverse_mass: wp.array(dtype=wp.float64), target: wp.array(dtype=wp.float64),
    travel: wp.array(dtype=wp.float64), output: wp.array(dtype=wp.vec3d),
):
    vertex = wp.tid()
    step = wp.vec3d(wp.float64(0.))
    count = wp.int32(0)
    edge_count = edges.shape[0]
    for neighbor in range(wp.int32(offsets[vertex]), wp.int32(offsets[vertex + 1])):
        slot = wp.int32(adjacency[neighbor])
        edge = slot % edge_count
        first, last = edges[edge, 0], edges[edge, 1]
        vector = x[last] - x[first]
        distance = wp.sqrt(wp.dot(vector, vector))
        excess = distance - target[edge]
        mobility = inverse_mass[first] + inverse_mass[last]
        # A roundoff-only correction must not enter the vertex average.
        if excess > wp.float64(1e-12) * target[edge] and mobility > wp.float64(0.):
            impulse = excess / wp.max(distance * mobility, wp.float64(1e-20))
            weight = inverse_mass[vertex] if slot < edge_count else -inverse_mass[vertex]
            step += weight * (vector * impulse)
            count += wp.int32(1)
    output[vertex] = x[vertex] + _limited(step / wp.float64(wp.max(count, 1)), travel[vertex])


def bounded_edge_sweeps(scene, position, edges, inverse_mass, target, travel, sweeps):
    """Accumulate each vertex's edge corrections in reference endpoint order."""
    plan = getattr(scene, '_warp_edge_stretch_plan', None)
    generation = getattr(scene, 'static_geometry_generation', 0)
    if plan is None or plan[0] != generation or plan[1] is not edges:
        endpoints = edges.T.flatten()
        counts = torch.bincount(endpoints, minlength=position.shape[1])
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
        adjacency = torch.argsort(endpoints, stable=True)
        plan = scene._warp_edge_stretch_plan = generation, edges, offsets, adjacency
    _, _, offsets, adjacency = plan
    stream = wp.stream_from_torch(torch.cuda.current_stream(position.device)) if position.is_cuda else None
    device = str(position.device)
    buffers = (torch.empty_like(position), torch.empty_like(position))
    inputs = tuple(wp.from_torch(tensor) for tensor in (edges, offsets, adjacency, inverse_mass,
                                                       target.reshape(-1), travel.reshape(-1)))
    value = position
    for sweep in range(sweeps):
        output = buffers[sweep % 2]
        wp.launch(_edge_vertex_update, position.shape[1],
                  (wp.from_torch(value[0], dtype=wp.vec3d), *inputs,
                   wp.from_torch(output[0], dtype=wp.vec3d)), device=device, stream=stream)
        value = output
    return value
