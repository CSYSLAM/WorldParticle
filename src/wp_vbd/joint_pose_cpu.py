"""Evaluate the driven-tree position and rotation chart in one Warp launch."""

import torch
import warp as wp

wp.set_module_options({'enable_backward': False, 'enable_fma': False})


@wp.func
def rotate(q: wp.quatd, x: wp.vec3d):
    axis = wp.vec3d(q[0], q[1], q[2])
    return x + wp.float64(2.) * wp.cross(axis, wp.cross(axis, x) + q[3] * x)


@wp.func
def multiply(a: wp.quatd, b: wp.quatd):
    first = wp.vec3d(a[0], a[1], a[2])
    second = wp.vec3d(b[0], b[1], b[2])
    axis = a[3] * second + b[3] * first + wp.cross(first, second)
    return wp.quatd(axis[0], axis[1], axis[2], a[3] * b[3] - wp.dot(first, second))


@wp.func
def normalize(q: wp.quatd):
    length = wp.sqrt(wp.max(wp.dot(q, q), wp.float64(1e-20)))
    return q / length


@wp.func
def inverse(q: wp.quatd):
    return wp.quatd(-q[0], -q[1], -q[2], q[3])


@wp.kernel
def pose(
    owners: wp.array2d(dtype=wp.int64), origin: wp.array(dtype=wp.float64),
    angular: wp.array(dtype=wp.vec3d), linear: wp.array(dtype=wp.vec3d),
    rest: wp.array(dtype=wp.quatd), parent_rotation: wp.array(dtype=wp.quatd),
    child_inverse: wp.array(dtype=wp.quatd), offsets: wp.array2d(dtype=wp.vec3d),
    command: wp.array2d(dtype=wp.float64), x: wp.array2d(dtype=wp.vec3d), q: wp.array2d(dtype=wp.quatd),
    reference_x: wp.array2d(dtype=wp.vec3d), reference_q: wp.array2d(dtype=wp.quatd),
    accepted_x: wp.array2d(dtype=wp.vec3d), accepted_q: wp.array2d(dtype=wp.quatd), carry: wp.bool,
):
    batch = wp.tid()
    for joint in range(owners.shape[0]):
        parent = owners[joint, 0]
        child = owners[joint, 1]
        coordinate = command[batch, joint] - origin[joint]
        turn = coordinate * angular[joint]
        angle = wp.sqrt(wp.max(wp.dot(turn, turn), wp.float64(1e-20)))
        axis = (wp.sin(angle / wp.float64(2.)) / angle) * turn
        rotation = normalize(wp.quatd(axis[0], axis[1], axis[2], wp.cos(angle / wp.float64(2.))))
        relative = multiply(rotation, rest[joint])
        parent_q = multiply(q[batch, parent], parent_rotation[joint])
        child_q = normalize(multiply(multiply(parent_q, relative), child_inverse[joint]))
        anchor = x[batch, parent] + rotate(q[batch, parent], offsets[joint, 0])
        x[batch, child] = anchor + rotate(parent_q, coordinate * linear[joint]) - rotate(child_q, offsets[joint, 1])
        q[batch, child] = child_q

    if carry:
        for joint in range(owners.shape[0]):
            child = owners[joint, 1]
            delta = multiply(q[batch, child], inverse(reference_q[batch, child]))
            x[batch, child] = x[batch, child] + rotate(delta, accepted_x[batch, child] - reference_x[batch, child])
            q[batch, child] = normalize(multiply(delta, accepted_q[batch, child]))


def evaluate(plan, value, state, carrier):
    """The tree plan is immutable; only the input pose and chart values change."""
    def pack(value, dtype=None):
        return wp.from_torch(value.contiguous(), dtype=dtype)

    packed = plan.get('warp_pose_kernel_plan')
    if packed is None:
        packed = [pack(plan[name], dtype) for name, dtype in (
            ('owners', None), ('origin', None), ('angular', wp.vec3d), ('linear', wp.vec3d),
            ('rest', wp.quatd), ('parent_frame_rotation', wp.quatd),
            ('child_frame_inverse', wp.quatd), ('frame_offsets', wp.vec3d))]
        plan['warp_pose_kernel_plan'] = packed
    x = state.x.clone(memory_format=torch.contiguous_format)
    q = state.q.clone(memory_format=torch.contiguous_format)
    x_view, q_view = pack(x, wp.vec3d), pack(q, wp.quatd)
    if carrier is None:
        references = (x_view, q_view, x_view, q_view)
    else:
        reference, accepted = carrier
        references = (pack(reference.x, wp.vec3d), pack(reference.q, wp.quatd),
                      pack(accepted.x, wp.vec3d), pack(accepted.q, wp.quatd))
    stream = wp.stream_from_torch(torch.cuda.current_stream(value.device)) if value.is_cuda else None
    wp.launch(pose, dim=len(value), device=str(value.device), stream=stream,
              inputs=[*packed, pack(value), x_view, q_view, *references, carrier is not None])
    return x, q
