"""Deterministic device sweeps for local self-contact position repair."""

import torch
import warp as wp

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.kernel
def _row_impulses(
    position: wp.array(dtype=wp.vec3d), first: wp.array(dtype=wp.int64), second: wp.array(dtype=wp.int64),
    axis: wp.array(dtype=wp.vec3d), tolerance: wp.array(dtype=wp.float64), inverse: wp.array(dtype=wp.float64),
    direction: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    a, b = first[row], second[row]
    mobility = inverse[a] + inverse[b]
    gap = wp.dot(position[b] - position[a], axis[row])
    error = wp.max(-wp.float64(.5) * tolerance[row] - gap, wp.float64(0.))
    impulse = wp.float64(0.)
    if mobility > wp.float64(0.):
        impulse = error / wp.max(mobility, wp.float64(1e-30))
    direction[row] = impulse * axis[row]
    active[row] = wp.int32(impulse > wp.float64(0.))


@wp.kernel
def _degrees(offsets: wp.array(dtype=wp.int64), incident: wp.array(dtype=wp.int64),
             active: wp.array(dtype=wp.int32), degree: wp.array(dtype=wp.int32),
             maximum: wp.array(dtype=wp.int32), find_maximum: wp.bool):
    vertex = wp.tid()
    count = wp.int32(0)
    rows = wp.int64(active.shape[0])
    for i in range(wp.int32(offsets[vertex]), wp.int32(offsets[vertex + 1])):
        count += active[incident[i] % rows]
    degree[vertex] = count
    if find_maximum and count > 0:
        wp.atomic_max(maximum, 0, count)


@wp.kernel
def _move_vertices(
    position: wp.array(dtype=wp.vec3d), reference: wp.array(dtype=wp.vec3d), anchored: wp.array(dtype=wp.vec3d),
    movable: wp.array(dtype=wp.bool), offsets: wp.array(dtype=wp.int64), incident: wp.array(dtype=wp.int64),
    first: wp.array(dtype=wp.int64), second: wp.array(dtype=wp.int64), inverse: wp.array(dtype=wp.float64),
    direction: wp.array(dtype=wp.vec3d), degree: wp.array(dtype=wp.int32), maximum: wp.array(dtype=wp.int32),
    bound: wp.float64, local_relaxation: wp.bool,
    output: wp.array(dtype=wp.vec3d),
):
    vertex = wp.tid()
    output[vertex] = anchored[vertex]
    if movable[vertex]:
        delta = wp.vec3d(wp.float64(0.))
        rows = wp.int64(direction.shape[0])
        for i in range(wp.int32(offsets[vertex]), wp.int32(offsets[vertex + 1])):
            side = incident[i]
            row = side % rows
            sign = -inverse[vertex] if side < rows else inverse[vertex]
            correction = sign * direction[row]
            if local_relaxation:
                other = second[row] if side < rows else first[row]
                relaxation = wp.float64(.8) / wp.float64(wp.max(1, wp.max(degree[vertex], degree[other])))
                correction = correction * relaxation
            delta += correction
        if not local_relaxation:
            delta = (wp.float64(.8) / wp.float64(wp.max(1, maximum[0]))) * delta
        offset = position[vertex] + delta - reference[vertex]
        scale = wp.min(wp.float64(1.), bound / wp.max(wp.sqrt(wp.dot(offset, offset)), wp.float64(1e-30)))
        output[vertex] = reference[vertex] + offset * scale


def vertex_adjacency(first, second, order, size):
    endpoints = torch.cat((first, second))[order]
    grouped = torch.argsort(endpoints, stable=True)
    vertices = torch.arange(size + 1, dtype=endpoints.dtype, device=endpoints.device)
    offsets = torch.searchsorted(endpoints[grouped], vertices)
    return offsets, order[grouped]


def project(sweep_positions, reference, anchored, movable, inverse, first, second, axis, tolerance, order,
            sweeps, motion_budget, local_relaxation, *, adjacency=None):
    """Evaluate row impulses and sum incident corrections in packed reference order."""
    size, rows = len(sweep_positions), len(first)
    if adjacency is None:
        adjacency = vertex_adjacency(first, second, order, size)
    impulses = sweep_positions.new_empty((rows, 3))
    active = torch.empty(rows, dtype=torch.int32, device=sweep_positions.device)
    degree = torch.empty(size, dtype=torch.int32, device=sweep_positions.device)
    max_count = torch.empty(1, dtype=torch.int32, device=sweep_positions.device)
    buffers = (torch.empty_like(sweep_positions), torch.empty_like(sweep_positions))
    stream = wp.stream_from_torch(torch.cuda.current_stream(sweep_positions.device)) if sweep_positions.is_cuda else None
    device = str(sweep_positions.device)

    def vector(tensor):
        return wp.from_torch(tensor, dtype=wp.vec3d)

    left, right, mobility = map(wp.from_torch, (first, second, inverse))
    adjacency = tuple(map(wp.from_torch, adjacency))
    impulses = vector(impulses)
    active, degree, maximum = map(wp.from_torch, (active, degree, max_count))
    row_inputs = (left, right, vector(axis), wp.from_torch(tolerance), mobility, impulses, active)
    vertex_inputs = (vector(reference), vector(anchored), wp.from_torch(movable), *adjacency, left, right,
                     mobility, impulses, degree, maximum, .99 * motion_budget, local_relaxation)
    positions = sweep_positions
    for sweep in range(sweeps):
        source = vector(positions)
        output = buffers[sweep % 2]
        if not local_relaxation:
            max_count.zero_()
        wp.launch(_row_impulses, rows, (source, *row_inputs), device=device, stream=stream)
        wp.launch(_degrees, size, (*adjacency, active, degree, maximum, not local_relaxation), device=device, stream=stream)
        wp.launch(_move_vertices, size, (source, *vertex_inputs, vector(output)), device=device, stream=stream)
        positions = output
    return positions
