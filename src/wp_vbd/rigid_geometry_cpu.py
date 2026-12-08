"""Evaluate double-precision collision witnesses from body and material poses."""

import warp as wp

from .joint_pose_cpu import rotate


wp.set_module_options({'enable_backward': False, 'enable_fma': False})


@wp.kernel
def _geometry(
    position: wp.array2d(dtype=wp.vec3d), rotation: wp.array2d(dtype=wp.quatd),
    center: wp.array(dtype=wp.vec3d), owner: wp.array2d(dtype=wp.int64),
    points: wp.array2d(dtype=wp.vec3d), offsets: wp.array2d(dtype=wp.vec3d),
    normals: wp.array(dtype=wp.vec3d), margins: wp.array2d(dtype=wp.float64),
    origin: wp.array3d(dtype=wp.vec3d), quaternion: wp.array3d(dtype=wp.quatd),
    skeleton: wp.array3d(dtype=wp.vec3d), surface: wp.array3d(dtype=wp.vec3d),
    depth: wp.array2d(dtype=wp.float64),
):
    batch, row = wp.tid()
    for slot in range(2):
        body = owner[row, slot]
        orientation = rotation[batch, body]
        x = position[batch, body] - rotate(orientation, center[body])
        point = points[row, slot]
        origin[batch, row, slot] = x
        quaternion[batch, row, slot] = orientation
        skeleton[batch, row, slot] = x + rotate(orientation, point)
        surface[batch, row, slot] = x + rotate(orientation, point + offsets[row, slot])
    difference = skeleton[batch, row, 1] - skeleton[batch, row, 0]
    depth[batch, row] = margins[row, 0] + margins[row, 1] - wp.dot(difference, normals[row])


def evaluate(state, center, contacts):
    shape = (len(state.x), len(contacts.owners), 2)
    origin = state.x.new_empty((*shape, 3))
    rotation = state.q.new_empty((*shape, 4))
    skeleton = state.x.new_empty((*shape, 3))
    surface = state.x.new_empty((*shape, 3))
    depth = state.x.new_empty(shape[:2])
    inputs = (
        (state.x, wp.vec3d), (state.q, wp.quatd), (center, wp.vec3d), (contacts.owners, wp.int64),
        (contacts.points, wp.vec3d), (contacts.offsets, wp.vec3d),
        (contacts.normal, wp.vec3d), (contacts.margins, wp.float64),
        (origin, wp.vec3d), (rotation, wp.quatd), (skeleton, wp.vec3d), (surface, wp.vec3d),
        (depth, wp.float64),
    )
    wp.launch(_geometry, dim=shape[:2], device='cpu',
              inputs=[wp.from_torch(tensor.contiguous(), dtype=dtype) for tensor, dtype in inputs])
    return origin, rotation, skeleton, surface, depth


@wp.kernel
def _surface_points(
    position: wp.array2d(dtype=wp.vec3d), rotation: wp.array2d(dtype=wp.quatd), center: wp.array(dtype=wp.vec3d),
    ids: wp.array2d(dtype=wp.int64), weights: wp.array3d(dtype=wp.float64), local: wp.array2d(dtype=wp.vec3d),
    points: wp.array3d(dtype=wp.vec3d), lever: wp.array2d(dtype=wp.vec3d),
):
    batch, row = wp.tid()
    body = ids[row, 0]
    arm = rotate(rotation[batch, row], local[row, 0] - center[body])
    lever[batch, row] = arm
    points[batch, row, 0] = position[batch, body] + arm
    first = position[batch, body] * weights[row, 1, 0]
    second = position[batch, ids[row, 1]] * weights[row, 1, 1]
    third = position[batch, ids[row, 2]] * weights[row, 1, 2]
    fourth = position[batch, ids[row, 3]] * weights[row, 1, 3]
    points[batch, row, 1] = ((first + second) + third) + fourth


def surface_points(position, rotation, center, ports):
    shape = (len(position), len(ports.ids))
    points = position.new_empty((*shape, 2, 3))
    lever = position.new_empty((*shape, 3))
    fields = ((position, wp.vec3d), (rotation, wp.quatd), (center, wp.vec3d),
              (ports.ids, wp.int64), (ports.weights, wp.float64), (ports.local_points, wp.vec3d),
              (points, wp.vec3d), (lever, wp.vec3d))
    wp.launch(_surface_points, dim=shape, device=str(position.device),
              inputs=[wp.from_torch(tensor.contiguous(), dtype=dtype) for tensor, dtype in fields])
    return points, lever
