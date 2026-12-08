"""Fused affine particle ports for large CUDA self-contact snapshots."""
import torch
import warp as wp

# The eager reference multiplies each slot before adding the four terms.
wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.kernel
def _particle_points(
    position: wp.array2d(dtype=wp.vec3d), ids: wp.array2d(dtype=wp.int64),
    weights: wp.array3d(dtype=wp.float64), output: wp.array3d(dtype=wp.vec3d),
):
    batch, row, endpoint = wp.tid()
    zero = wp.vec3d(wp.float64(0.0))
    a = (position[batch, ids[row, 0]] + zero) * weights[row, endpoint, 0]
    b = (position[batch, ids[row, 1]] + zero) * weights[row, endpoint, 1]
    c = (position[batch, ids[row, 2]] + zero) * weights[row, endpoint, 2]
    d = (position[batch, ids[row, 3]] + zero) * weights[row, endpoint, 3]
    output[batch, row, endpoint] = ((a + b) + c) + d


def particle_points(position, ids, weights):
    output = position.new_empty((len(position), len(ids), 2, 3))
    stream = wp.stream_from_torch(torch.cuda.current_stream(position.device))
    wp.launch(_particle_points, (len(position), len(ids), 2), (
        wp.from_torch(position, dtype=wp.vec3d), wp.from_torch(ids), wp.from_torch(weights),
        wp.from_torch(output, dtype=wp.vec3d),
    ), device=str(position.device), stream=stream)
    return output


@wp.kernel
def _inspect_four_slot_ports(
    owners: wp.array2d(dtype=wp.int64), weights: wp.array3d(dtype=wp.float64),
    totals: wp.array2d(dtype=wp.float64), rigid: wp.array2d(dtype=wp.bool),
    local: wp.array2d(dtype=wp.vec3d), bodies: wp.array(dtype=wp.bool),
    surface: bool, flags: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    mask = wp.int32(0)
    for slot in range(4):
        index = owners[row, slot]
        if index < wp.int64(-1) or index >= wp.int64(len(bodies)):
            mask |= wp.int32(1)
        for earlier in range(slot):
            if index >= wp.int64(0) and owners[row, earlier] == index:
                mask |= wp.int32(256)
    for endpoint in range(2):
        rigid_end = rigid[row, endpoint]
        if rigid_end:
            mask |= wp.int32(128)
        point = local[row, endpoint]
        if not wp.isfinite(point[0]) or not wp.isfinite(point[1]) or not wp.isfinite(point[2]):
            mask |= wp.int32(2)
        if wp.abs(totals[row, endpoint] - wp.float64(1.0)) > wp.float64(1.0e-12):
            mask |= wp.int32(4)
        nonzero = wp.int32(0)
        for slot in range(4):
            value = weights[row, endpoint, slot]
            index = owners[row, slot]
            if not wp.isfinite(value):
                mask |= wp.int32(2)
            if value < wp.float64(0.0):
                mask |= wp.int32(4)
            if index < wp.int64(0) and value != wp.float64(0.0):
                mask |= wp.int32(8)
            if value > wp.float64(0.0):
                nonzero += wp.int32(1)
                valid_index = wp.clamp(index, wp.int64(0), wp.int64(len(bodies) - 1))
                if bodies[valid_index] != rigid_end:
                    mask |= wp.int32(16)
            if surface:
                if endpoint == 0 and (not rigid_end or (slot == 0 and value != wp.float64(1.0))
                                      or (slot > 0 and value != wp.float64(0.0))):
                    mask |= wp.int32(64)
                if endpoint == 1 and (rigid_end or (slot == 0 and value != wp.float64(0.0))):
                    mask |= wp.int32(64)
        if rigid_end and nonzero != wp.int32(1):
            mask |= wp.int32(32)
    if mask != wp.int32(0):
        wp.atomic_or(flags, 0, mask)


def inspect_four_slot_ports(owners, weights, totals, rigid, local, bodies, *, surface):
    """Check the existing owner and affine contracts with one host read."""
    flags = torch.zeros(1, dtype=torch.int32, device=owners.device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(owners.device))
    wp.launch(_inspect_four_slot_ports, len(owners), (
        wp.from_torch(owners), wp.from_torch(weights), wp.from_torch(totals[..., 0]),
        wp.from_torch(rigid), wp.from_torch(local, dtype=wp.vec3d), wp.from_torch(bodies),
        surface, wp.from_torch(flags),
    ), device=str(owners.device), stream=stream)
    mask = int(flags[0])
    return tuple(bool(mask & (1 << index)) for index in range(9))
