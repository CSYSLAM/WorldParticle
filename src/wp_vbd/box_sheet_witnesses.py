"""Project box-face probes onto the triangles of a receiving shell."""

import torch
import warp as wp


wp.set_module_options({'enable_backward': False, 'enable_fma': False})


@wp.func
def _project_row(x: wp.array2d(dtype=wp.vec3d), batch: int, indices: wp.vec3l,
                 probe: wp.vec3d, normal: wp.vec3d):
    anchor = x[batch, indices[0]]
    edge1 = x[batch, indices[1]] - anchor
    edge2 = x[batch, indices[2]] - anchor
    delta = probe - anchor
    determinant = wp.dot(wp.cross(edge1, edge2), normal)
    nondegenerate = wp.abs(determinant) > wp.float64(1e-12)
    denominator = wp.where(nondegenerate, determinant, wp.float64(1.0))
    u = wp.dot(wp.cross(delta, edge2), normal) / denominator
    v = wp.dot(wp.cross(edge1, delta), normal) / denominator
    intersects = (nondegenerate and u >= wp.float64(-1e-7) and v >= wp.float64(-1e-7)
                  and u + v <= wp.float64(1.0 + 1e-7))
    height = wp.dot(delta, normal) - u * wp.dot(edge1, normal) - v * wp.dot(edge2, normal)
    return wp.vec3d(wp.where(intersects, height, wp.float64(wp.inf)), u, v)


@wp.kernel
def _project(
    x: wp.array2d(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3l),
    probes: wp.array2d(dtype=wp.vec3d), up: wp.array(dtype=wp.vec3d),
    gaps: wp.array3d(dtype=wp.float64), first: wp.array3d(dtype=wp.float64),
    second: wp.array3d(dtype=wp.float64), barycentric: bool,
):
    batch, probe, face = wp.tid()
    row = _project_row(x, batch, faces[face], probes[batch, probe], up[0])
    gaps[batch, probe, face] = row[0]
    if barycentric:
        first[batch, probe, face] = row[1]
        second[batch, probe, face] = row[2]


@wp.func
def _nearest_face(x: wp.array2d(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3l),
                  batch: int, point: wp.vec3d, normal: wp.vec3d):
    best_face = int(0)
    best = _project_row(x, batch, faces[0], point, normal)
    for face in range(1, faces.shape[0]):
        row = _project_row(x, batch, faces[face], point, normal)
        if row[0] < best[0]:
            best = row
            best_face = face
    return best, best_face


@wp.kernel
def _nearest(
    x: wp.array2d(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3l),
    probes: wp.array2d(dtype=wp.vec3d), up: wp.array(dtype=wp.vec3d),
    gaps: wp.array2d(dtype=wp.float64), first: wp.array2d(dtype=wp.float64),
    second: wp.array2d(dtype=wp.float64), indices: wp.array2d(dtype=wp.int64),
):
    batch, probe = wp.tid()
    best, best_face = _nearest_face(x, faces, batch, probes[batch, probe], up[0])
    gaps[batch, probe] = best[0]
    first[batch, probe] = best[1]
    second[batch, probe] = best[2]
    indices[batch, probe] = wp.int64(best_face)


@wp.func
def _rotate(vector: wp.vec3d, scalar: wp.float64, point: wp.vec3d):
    return point + wp.float64(2.) * wp.cross(vector, wp.cross(vector, point) + scalar * point)


@wp.kernel
def _nearest_box(
    x: wp.array2d(dtype=wp.vec3d), q: wp.array2d(dtype=wp.quatd), faces: wp.array(dtype=wp.vec3l),
    owner: int, center: wp.vec3d, local_q: wp.quatd, half: wp.vec3d, upward: wp.vec3d,
    gaps: wp.array2d(dtype=wp.float64), probes: wp.array2d(dtype=wp.vec3d),
    indices: wp.array2d(dtype=wp.int64), weights: wp.array2d(dtype=wp.vec3d),
):
    batch, probe = wp.tid()
    body = q[batch, owner]
    body_vector = wp.vec3d(body[0], body[1], body[2])
    local_vector = wp.vec3d(local_q[0], local_q[1], local_q[2])
    vector = body[3] * local_vector + local_q[3] * body_vector + wp.cross(body_vector, local_vector)
    scalar = body[3] * local_q[3] - wp.dot(body_vector, local_vector)
    direction = _rotate(-vector, scalar, upward)
    axis = int(0)
    for component in range(1, 3):
        if wp.abs(direction[component]) > wp.abs(direction[axis]):
            axis = component

    signs = wp.vec3d(wp.float64(2 * (probe // 4 % 2) - 1), wp.float64(2 * (probe // 2 % 2) - 1),
                    wp.float64(2 * (probe % 2) - 1))
    if probe == 8:
        signs = wp.vec3d(wp.float64(0.))
    local = wp.cw_mul(signs, half)
    sign = wp.float64(0.)
    if direction[axis] > wp.float64(0.):
        sign = wp.float64(1.)
    elif direction[axis] < wp.float64(0.):
        sign = wp.float64(-1.)
    local[axis] = -sign * half[axis]
    point = x[batch, owner] + _rotate(body_vector, body[3], center) + _rotate(vector, scalar, local)
    best, best_face = _nearest_face(x, faces, batch, point, upward)
    gaps[batch, probe] = wp.where(probe == 8 or signs[axis] > wp.float64(0.), best[0], wp.float64(wp.inf))
    probes[batch, probe] = point
    indices[batch, probe] = wp.int64(best_face)
    weights[batch, probe] = wp.vec3d(wp.float64(1.) - best[1] - best[2], best[1], best[2])


def project(x, faces, probes, upward, *, barycentric):
    shape = (*probes.shape[:2], len(faces))
    gap = x.new_empty(shape)
    u, v = (x.new_empty(shape), x.new_empty(shape)) if barycentric else (gap, gap)
    inputs = ((x, wp.vec3d), (faces, wp.vec3l), (probes, wp.vec3d), (upward[None], wp.vec3d),
              (gap, wp.float64), (u, wp.float64), (v, wp.float64))
    stream = wp.stream_from_torch(torch.cuda.current_stream(x.device)) if x.is_cuda else None
    wp.launch(_project, dim=shape, device=str(x.device), stream=stream,
              inputs=[wp.from_torch(tensor.contiguous(), dtype=dtype) for tensor, dtype in inputs] + [barycentric])
    return gap, u, v


def nearest_cpu(x, faces, probes, upward):
    """Return the first closest triangle and its barycentrics for each probe."""
    shape = probes.shape[:2]
    gap, u, v = (x.new_empty(shape) for _ in range(3))
    triangle = torch.empty(shape, dtype=torch.long, device=x.device)
    fields = ((x, wp.vec3d), (faces, wp.vec3l), (probes, wp.vec3d), (upward[None], wp.vec3d),
              (gap, wp.float64), (u, wp.float64), (v, wp.float64), (triangle, wp.int64))
    wp.launch(_nearest, dim=shape, device='cpu',
              inputs=[wp.from_torch(tensor.contiguous(), dtype=dtype) for tensor, dtype in fields])
    return gap, u, v, triangle


def nearest_box_cpu(x, q, faces, owner, shape):
    """Transform and project the nine lower-face box probes in one CPU launch."""
    batch = len(x)
    gap = x.new_empty((batch, 9))
    probes = x.new_empty((batch, 9, 3))
    indices = torch.empty((batch, 9), dtype=torch.long, device=x.device)
    weights = x.new_empty((batch, 9, 3))
    center, local_q, half, upward = shape
    fields = ((x, wp.vec3d), (q, wp.quatd), (faces, wp.vec3l))
    inputs = [wp.from_torch(tensor.contiguous(), dtype=dtype) for tensor, dtype in fields]
    parameters = (wp.vec3d(*center.tolist()), wp.quatd(*local_q.tolist()),
                  wp.vec3d(*half.tolist()), wp.vec3d(*upward.tolist()))
    outputs = (wp.from_torch(gap), wp.from_torch(probes, dtype=wp.vec3d), wp.from_torch(indices),
               wp.from_torch(weights, dtype=wp.vec3d))
    wp.launch(_nearest_box, dim=(batch, 9), device='cpu', inputs=(*inputs, owner, *parameters, *outputs))
    return gap, probes, faces[indices], weights
