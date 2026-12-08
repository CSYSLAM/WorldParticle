"""Local CUDA position impulses for already identified triangle pairs."""

import torch
import warp as wp


@wp.func
def _write_pair_impulse(
    points: wp.array(dtype=wp.vec3d),
    owners: wp.array2d(dtype=wp.int64),
    axes: wp.array2d(dtype=wp.vec3d),
    valid: wp.array2d(dtype=wp.bool),
    inverse_mass: wp.array(dtype=wp.float64),
    gap: wp.float64,
    count: wp.int32,
    ids: wp.array(dtype=wp.int64),
    increments: wp.array(dtype=wp.vec3d),
    row: wp.int32,
):
    first = owners[row, 0]
    second = owners[row, 3]
    best = wp.float64(1.e300)
    movement = wp.vec3d(0., 0., 0.)
    for j in range(axes.shape[1]):
        if not valid[row, j]:
            continue
        direction = axes[row, j]
        a = owners[row, 0]
        b = owners[row, 3]
        ahead = wp.dot(points[a], direction)
        behind = wp.dot(points[b], direction)
        for k in range(1, 3):
            left = owners[row, k]
            right = owners[row, k + 3]
            front = wp.dot(points[left], direction)
            back = wp.dot(points[right], direction)
            if front > ahead:
                a = left
                ahead = front
            if back < behind:
                b = right
                behind = back
        mobility = inverse_mass[a] + inverse_mass[b]
        if mobility > wp.float64(0.):
            move = wp.max(wp.float64(0.), gap - (behind - ahead))
            score = move * move / wp.max(mobility, wp.float64(1.e-20))
            if score < best:
                best = score
                first = a
                second = b
                movement = (move / wp.max(mobility, wp.float64(1.e-20))) * direction
    ids[row] = first
    ids[row + count] = second
    increments[row] = -inverse_mass[first] * movement
    increments[row + count] = inverse_mass[second] * movement


@wp.func
def _write_retracted_point(
    previous: wp.array(dtype=wp.vec3d),
    proposed: wp.array(dtype=wp.vec3d),
    ids: wp.array(dtype=wp.int64),
    increments: wp.array(dtype=wp.vec3d),
    maximum: wp.float64,
    output: wp.array(dtype=wp.vec3d),
    point: wp.int32,
):
    mobility_count = wp.int32(0)
    offset = wp.vec3d(0., 0., 0.)
    # Keep witness order so repeated calls do not depend on atomics.
    for i in range(ids.shape[0]):
        if ids[i] == wp.int64(point):
            movement = increments[i]
            offset += movement
            if wp.dot(movement, movement) > wp.float64(0.):
                mobility_count += 1
    previous_to_proposed = previous[point] + wp.float64(.85) * offset / wp.float64(
        wp.max(1, mobility_count)
    ) - proposed[point]
    length = wp.length(previous_to_proposed)
    scale = wp.min(wp.float64(1.), maximum / wp.max(length, wp.float64(1.e-20)))
    output[point] = proposed[point] + scale * previous_to_proposed


@wp.kernel
def _pair_impulses(
    points: wp.array(dtype=wp.vec3d),
    owners: wp.array2d(dtype=wp.int64),
    axes: wp.array2d(dtype=wp.vec3d),
    valid: wp.array2d(dtype=wp.bool),
    inverse_mass: wp.array(dtype=wp.float64),
    gap: wp.float64,
    count: wp.int32,
    ids: wp.array(dtype=wp.int64),
    increments: wp.array(dtype=wp.vec3d),
):
    _write_pair_impulse(points, owners, axes, valid, inverse_mass, gap, count, ids, increments, wp.tid())


@wp.kernel
def _gather_impulses(
    previous: wp.array(dtype=wp.vec3d),
    proposed: wp.array(dtype=wp.vec3d),
    ids: wp.array(dtype=wp.int64),
    increments: wp.array(dtype=wp.vec3d),
    maximum: wp.float64,
    output: wp.array(dtype=wp.vec3d),
):
    _write_retracted_point(previous, proposed, ids, increments, maximum, output, wp.tid())


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __syncthreads();
#endif
""")
def _sync_projection_block():
    ...


@wp.kernel
def _project_one_block(
    incoming: wp.array(dtype=wp.vec3d),
    proposed: wp.array(dtype=wp.vec3d),
    owners: wp.array2d(dtype=wp.int64),
    axes: wp.array2d(dtype=wp.vec3d),
    valid: wp.array2d(dtype=wp.bool),
    inverse_mass: wp.array(dtype=wp.float64),
    gap: wp.float64,
    count: wp.int32,
    ids: wp.array(dtype=wp.int64),
    increments: wp.array(dtype=wp.vec3d),
    maximum: wp.float64,
    passes: wp.int32,
    first: wp.array(dtype=wp.vec3d),
    second: wp.array(dtype=wp.vec3d),
):
    lane = wp.tid()
    source = incoming
    for index in range(passes):
        target = first
        if index % 2 == 1:
            target = second
        if lane < count:
            _write_pair_impulse(source, owners, axes, valid, inverse_mass, gap, count, ids, increments, lane)
        _sync_projection_block()
        if lane < source.shape[0]:
            _write_retracted_point(source, proposed, ids, increments, maximum, target, lane)
        _sync_projection_block()
        source = target


def project(points, candidate, owners, axes, positive_before, inverse_mass, gap, maximum_shift, passes, *,
            single_block=False):
    stream = wp.stream_from_torch(torch.cuda.current_stream(points.device)) if points.is_cuda else None
    device = str(points.device)
    count = len(owners)
    ids = torch.empty(2 * count, device=points.device, dtype=torch.long)
    increments = points.new_empty(2 * count, 3)
    work = (torch.empty_like(points), torch.empty_like(points))
    owner_rows = owners.reshape(count, 6).contiguous()
    packet = (wp.from_torch(owner_rows), wp.from_torch(axes.contiguous(), dtype=wp.vec3d),
              wp.from_torch(positive_before.contiguous()), wp.from_torch(inverse_mass),
              gap, count, wp.from_torch(ids), wp.from_torch(increments, dtype=wp.vec3d))
    origin = wp.from_torch(candidate.contiguous(), dtype=wp.vec3d)
    source = wp.from_torch(points.contiguous(), dtype=wp.vec3d)
    # All threads must enter every barrier, including lanes with no vertex
    # or contact pair. Larger meshes retain the two-kernel projection.
    if single_block and points.is_cuda and max(count, len(points)) <= 256:
        buffers = tuple(wp.from_torch(value, dtype=wp.vec3d) for value in work)
        wp.launch(_project_one_block, 256, inputs=(source, origin, *packet, maximum_shift, passes, *buffers),
                  device=device, stream=stream, block_dim=256, max_blocks=1)
        return work[(passes - 1) % 2]
    for index in range(passes):
        output = wp.from_torch(work[index % 2], dtype=wp.vec3d)
        wp.launch(_pair_impulses, count, inputs=(source, *packet), device=device, stream=stream)
        wp.launch(_gather_impulses, len(points), inputs=(source, origin, *packet[-2:], maximum_shift, output),
                  device=device, stream=stream)
        source = output
    return work[(passes - 1) % 2]
