"""Check the existing finite oriented-overlap bounds with Warp kernels."""

import torch
import warp as wp


wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.func
def _dot(a: wp.vec3d, b: wp.vec3d) -> wp.float64:
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]


@wp.func
def _native_position(p: wp.vec3d) -> wp.vec3d:
    return wp.vec3d(wp.float64(wp.float32(p[0])), wp.float64(wp.float32(p[1])),
                    wp.float64(wp.float32(p[2])))


@wp.kernel
def _material_motion(
    current: wp.array(dtype=wp.vec3d), reference: wp.array(dtype=wp.vec3d),
    motion_budget: wp.float64, check_native: bool, failed: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    p = current[i]
    d = p - reference[i]
    if (not wp.isfinite(p[0]) or not wp.isfinite(p[1]) or not wp.isfinite(p[2])
            or wp.sqrt(_dot(d, d)) > motion_budget):
        wp.atomic_max(failed, 0, wp.int32(1))
    elif check_native:
        published = _native_position(p)
        travel = published - reference[i]
        if wp.sqrt(_dot(travel, travel)) > motion_budget:
            wp.atomic_max(failed, 0, wp.int32(1))


@wp.func
def _gap(p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d, p3: wp.vec3d,
         axis: wp.vec3d, is_vertex_face: bool) -> wp.float64:
    first = wp.max(_dot(p0, axis), _dot(p1, axis))
    c = _dot(p2, axis)
    d = _dot(p3, axis)
    if is_vertex_face:
        return d - wp.max(first, c)
    return wp.min(c, d) - first


@wp.func
def _screen_oriented_gap(
    p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d, p3: wp.vec3d,
    axis: wp.vec3d, tolerance: wp.float64, is_vertex_face: bool,
) -> bool:
    # Each projection has three rounded coordinate/axis products and two
    # additions. Max/min preserve their absolute error bound. The difference
    # and its comparison with the rounded tolerance need additional slack.
    # A wide error margin also covers rounding the authored F64 positions
    # to the native F32 representation. The precise path handles near ties.
    a, b, c, d = wp.vec3(p0), wp.vec3(p1), wp.vec3(p2), wp.vec3(p3)
    direction = wp.vec3(axis)
    ab = wp.max(wp.dot(a, direction), wp.dot(b, direction))
    projected_c = wp.dot(c, direction)
    projected_d = wp.dot(d, direction)
    delta = wp.min(projected_c, projected_d) - ab
    if is_vertex_face:
        delta = projected_d - wp.max(ab, projected_c)
    coordinates = wp.max(wp.max(wp.max(wp.abs(a), wp.abs(b)), wp.max(wp.abs(c), wp.abs(d))),
                         wp.vec3(1.0))
    magnitude = wp.dot(coordinates, wp.abs(direction))
    limit = wp.float32(tolerance)
    margin = wp.float32(32.0 * 1.1920928955078125e-7) * (magnitude + wp.abs(limit) + 1.0)
    return wp.isfinite(delta) and wp.isfinite(margin) and delta > -limit + margin


@wp.kernel
def _oriented_gap(
    current: wp.array(dtype=wp.vec3d), owners: wp.array2d(dtype=wp.int64),
    normal: wp.array(dtype=wp.vec3d), tolerance: wp.array(dtype=wp.float64),
    is_vertex_face: bool, check_native: bool, screen_float32: bool,
    failed: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    axis = normal[row]
    p0 = current[owners[row, 0]]
    p1 = current[owners[row, 1]]
    p2 = current[owners[row, 2]]
    p3 = current[owners[row, 3]]
    if screen_float32 and _screen_oriented_gap(p0, p1, p2, p3, axis, tolerance[row], is_vertex_face):
        return
    if _gap(p0, p1, p2, p3, axis, is_vertex_face) < -tolerance[row]:
        wp.atomic_max(failed, 0, wp.int32(1))
    elif check_native:
        gap = _gap(_native_position(p0), _native_position(p1), _native_position(p2),
                   _native_position(p3), axis, is_vertex_face)
        if gap < -tolerance[row]:
            wp.atomic_max(failed, 0, wp.int32(1))


def bounded_path(positions, snapshot, tolerances):
    """Use the same features, reference frames and finite overlap limits."""
    stream = wp.stream_from_torch(torch.cuda.current_stream(positions.device)) if positions.is_cuda else None
    failed = positions.new_zeros(1, dtype=torch.int32)
    native = wp.from_torch(positions, dtype=wp.vec3d)
    flag = wp.from_torch(failed)
    check_native = getattr(snapshot, 'native_float32_positions', False)
    wp.launch(_material_motion, len(positions), (
        native, wp.from_torch(snapshot.reference, dtype=wp.vec3d), snapshot.motion_budget, check_native, flag,
    ), device=str(positions.device), stream=stream)
    for owners, geometry, tolerance in zip(snapshot.owners, snapshot.geometry, tolerances):
        if len(owners):
            wp.launch(_oriented_gap, len(owners), (
                native, wp.from_torch(owners), wp.from_torch(geometry.separating_axis, dtype=wp.vec3d),
                wp.from_torch(tolerance), geometry.kind == 9, check_native, positions.is_cuda, flag,
            ), device=str(positions.device), stream=stream)
    return failed[0] == 0
