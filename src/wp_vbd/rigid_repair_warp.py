"""Fused CUDA Warp kernels for rigid contact geometry & overlap repair (CUDA-Graph safe)."""
import os
import torch
import warp as wp
from .data import State
from .joint_pose_cpu import rotate


@wp.func
def _quat_exp(v: wp.vec3d) -> wp.quatd:
    theta = wp.length(v)
    half = wp.float64(0.5) * theta
    if theta > wp.float64(1e-8):
        s = wp.sin(half) / theta
    else:
        s = wp.float64(0.5) - theta * theta / wp.float64(48.0)
    return wp.quatd(v[0] * s, v[1] * s, v[2] * s, wp.cos(half))


@wp.func
def _quat_mul(a: wp.quatd, b: wp.quatd) -> wp.quatd:
    return wp.quatd(
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    )


@wp.kernel
def _geometry_cuda(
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


@wp.kernel
def _repair_accum_cuda(
    trial_x: wp.array2d(dtype=wp.vec3d),
    skeleton: wp.array3d(dtype=wp.vec3d),
    owners: wp.array2d(dtype=wp.int64),
    normals: wp.array(dtype=wp.vec3d),
    material: wp.array(dtype=wp.float64),
    overlap: wp.array2d(dtype=wp.float64),
    bound: wp.array2d(dtype=wp.float64),
    inv_mass: wp.array4d(dtype=wp.float64),
    selected: wp.array2d(dtype=wp.uint8),
    use_selected: int,
    target_fraction: wp.float64,
    update_buf: wp.array3d(dtype=wp.float64),
    count_buf: wp.array2d(dtype=wp.float64),
):
    b, r = wp.tid()
    ov = overlap[b, r]
    bd = bound[b, r]
    if ov <= bd or material[r] <= wp.float64(0.0):
        return
    if use_selected != 0 and selected[b, r] == wp.uint8(0):
        return
    nrm = normals[r]
    o0 = owners[r, 0]
    o1 = owners[r, 1]
    lev0 = skeleton[b, r, 0] - trial_x[b, o0]
    lev1 = skeleton[b, r, 1] - trial_x[b, o1]
    c0 = wp.cross(lev0, nrm)
    c1 = wp.cross(lev1, nrm)
    # j0 = (-nrm, -c0), j1 = (+nrm, +c1)
    j0 = wp.vector(-nrm[0], -nrm[1], -nrm[2], -c0[0], -c0[1], -c0[2], dtype=wp.float64)
    j1 = wp.vector(nrm[0], nrm[1], nrm[2], c1[0], c1[1], c1[2], dtype=wp.float64)
    d0 = wp.vector(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), dtype=wp.float64)
    d1 = wp.vector(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), dtype=wp.float64)
    comp = wp.float64(0.0)
    nz0 = int(0)
    nz1 = int(0)
    for i in range(6):
        s0 = wp.float64(0.0)
        s1 = wp.float64(0.0)
        for k in range(6):
            s0 += inv_mass[b, o0, i, k] * j0[k]
            s1 += inv_mass[b, o1, i, k] * j1[k]
        d0[i] = s0
        d1[i] = s1
        comp += j0[i] * s0 + j1[i] * s1
        if s0 != wp.float64(0.0):
            nz0 = 1
        if s1 != wp.float64(0.0):
            nz1 = 1
    if comp <= wp.float64(1e-12):
        return
    sc = (ov - target_fraction * bd) / comp
    for i in range(6):
        wp.atomic_add(update_buf, b, o0, i, d0[i] * sc)
        wp.atomic_add(update_buf, b, o1, i, d1[i] * sc)
    if nz0 != 0:
        wp.atomic_add(count_buf, b, o0, wp.float64(1.0))
    if nz1 != 0:
        wp.atomic_add(count_buf, b, o1, wp.float64(1.0))


@wp.kernel
def _repair_apply_cuda(
    trial_x: wp.array2d(dtype=wp.vec3d),
    trial_q: wp.array2d(dtype=wp.quatd),
    update_buf: wp.array3d(dtype=wp.float64),
    count_buf: wp.array2d(dtype=wp.float64),
    body_radius: wp.array(dtype=wp.float64),
    dof: wp.array2d(dtype=wp.float64),
    maximum_travel: wp.float64,
    out_x: wp.array2d(dtype=wp.vec3d),
    out_q: wp.array2d(dtype=wp.quatd),
):
    b, n = wp.tid()
    cnt = count_buf[b, n]
    if cnt < wp.float64(1.0):
        cnt = wp.float64(1.0)
    ux = update_buf[b, n, 0] / cnt
    uy = update_buf[b, n, 1] / cnt
    uz = update_buf[b, n, 2] / cnt
    wx = update_buf[b, n, 3] / cnt
    wy = update_buf[b, n, 4] / cnt
    wz = update_buf[b, n, 5] / cnt
    lin_n = wp.sqrt(ux * ux + uy * uy + uz * uz)
    ang_n = wp.sqrt(wx * wx + wy * wy + wz * wz)
    travel = lin_n + body_radius[n] * ang_n
    sc = maximum_travel / wp.max(travel, maximum_travel)
    dx = ux * sc * dof[n, 0]
    dy = uy * sc * dof[n, 1]
    dz = uz * sc * dof[n, 2]
    rx = wx * sc * dof[n, 3]
    ry = wy * sc * dof[n, 4]
    rz = wz * sc * dof[n, 5]
    tx = trial_x[b, n]
    out_x[b, n] = wp.vec3d(tx[0] + dx, tx[1] + dy, tx[2] + dz)
    dq = _quat_exp(wp.vec3d(rx, ry, rz))
    q_new = _quat_mul(dq, trial_q[b, n])
    qn = wp.sqrt(q_new[0]*q_new[0] + q_new[1]*q_new[1] + q_new[2]*q_new[2] + q_new[3]*q_new[3])
    inv_qn = wp.float64(1.0) / wp.max(qn, wp.float64(1e-20))
    out_q[b, n] = wp.quatd(q_new[0]*inv_qn, q_new[1]*inv_qn, q_new[2]*inv_qn, q_new[3]*inv_qn)


def warp_repair_enabled():
    if torch.compiler.is_compiling(): return False
    return os.environ.get('WP_VBD_WARP_REPAIR', '1') != '0'


def evaluate_geometry_cuda(state, center, contacts):
    B, C = len(state.x), len(contacts.owners)
    shape = (B, C, 2)
    origin = state.x.new_empty((*shape, 3))
    rotation = state.q.new_empty((*shape, 4))
    skeleton = state.x.new_empty((*shape, 3))
    surface = state.x.new_empty((*shape, 3))
    depth = state.x.new_empty((B, C))
    stream = wp.stream_from_torch(torch.cuda.current_stream(state.x.device))
    dev = wp.device_from_torch(state.x.device)
    wp.launch(
        _geometry_cuda, dim=(B, C), device=dev, stream=stream,
        inputs=[
            wp.from_torch(state.x.contiguous(), dtype=wp.vec3d),
            wp.from_torch(state.q.contiguous(), dtype=wp.quatd),
            wp.from_torch(center.contiguous(), dtype=wp.vec3d),
            wp.from_torch(contacts.owners.contiguous(), dtype=wp.int64),
            wp.from_torch(contacts.points.contiguous(), dtype=wp.vec3d),
            wp.from_torch(contacts.offsets.contiguous(), dtype=wp.vec3d),
            wp.from_torch(contacts.normal.contiguous(), dtype=wp.vec3d),
            wp.from_torch(contacts.margins.contiguous(), dtype=wp.float64),
            wp.from_torch(origin, dtype=wp.vec3d),
            wp.from_torch(rotation, dtype=wp.quatd),
            wp.from_torch(skeleton, dtype=wp.vec3d),
            wp.from_torch(surface, dtype=wp.vec3d),
            wp.from_torch(depth, dtype=wp.float64),
        ],
    )
    return origin, rotation, skeleton, surface, depth


def correct_overlap_cuda(scene, trial, contacts, overlap, bound, inverse_mass, *,
                         maximum_travel, skeleton, target_fraction=.8, selected_rows=None):
    B, N = trial.x.shape[:2]
    C = len(contacts.owners)
    dev = wp.device_from_torch(trial.x.device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(trial.x.device))
    update_buf = trial.x.new_zeros((B, N, 6))
    count_buf = trial.x.new_zeros((B, N))
    if selected_rows is not None:
        sel = selected_rows.to(torch.uint8).contiguous()
        use_sel = 1
    else:
        sel = torch.empty((B, C), device=trial.x.device, dtype=torch.uint8)
        use_sel = 0
    wp.launch(
        _repair_accum_cuda, dim=(B, C), device=dev, stream=stream,
        inputs=[
            wp.from_torch(trial.x.contiguous(), dtype=wp.vec3d),
            wp.from_torch(skeleton.contiguous(), dtype=wp.vec3d),
            wp.from_torch(contacts.owners.contiguous(), dtype=wp.int64),
            wp.from_torch(contacts.normal.contiguous(), dtype=wp.vec3d),
            wp.from_torch(contacts.material.contiguous(), dtype=wp.float64),
            wp.from_torch(overlap.contiguous(), dtype=wp.float64),
            wp.from_torch(bound.contiguous(), dtype=wp.float64),
            wp.from_torch(inverse_mass.contiguous(), dtype=wp.float64),
            wp.from_torch(sel, dtype=wp.uint8),
            use_sel, float(target_fraction),
            wp.from_torch(update_buf, dtype=wp.float64),
            wp.from_torch(count_buf, dtype=wp.float64),
        ],
    )
    out_x = torch.empty_like(trial.x)
    out_q = torch.empty_like(trial.q)
    wp.launch(
        _repair_apply_cuda, dim=(B, N), device=dev, stream=stream,
        inputs=[
            wp.from_torch(trial.x.contiguous(), dtype=wp.vec3d),
            wp.from_torch(trial.q.contiguous(), dtype=wp.quatd),
            wp.from_torch(update_buf, dtype=wp.float64),
            wp.from_torch(count_buf, dtype=wp.float64),
            wp.from_torch(scene.body_radius.to(trial.x.dtype).contiguous(), dtype=wp.float64),
            wp.from_torch(scene.dof.reshape(N, 6).to(trial.x.dtype).contiguous(), dtype=wp.float64),
            float(maximum_travel),
            wp.from_torch(out_x, dtype=wp.vec3d),
            wp.from_torch(out_q, dtype=wp.quatd),
        ],
    )
    return State(out_x, out_q, trial.v, trial.omega)
