"""Pure VBD tabletop pickup with one or two prescribed two-finger grippers."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wp_vbd.newton_source import activate_newton_source, source_record
from wp_vbd.gpu_ownership import claim_cuda

TABLE_TOP = .2
SIDE = .18
PAD_HALF = np.array([.006, .011, .008])
RESOLUTION = 24
RADIUS = .0015
DT = 1 / 600
HOLD_START = 2.4
DURATION = 3.


def ramp(time, start, stop):
    progress = np.clip((time - start) / (stop - start), 0., 1.)
    return progress * progress * (3 - 2 * progress)


def fingertip_poses(time, grippers, approach, clearance, closed_half_gap):
    x = .023 if approach == 'press' else .019 + .004 * ramp(time, .55, .92)
    height = TABLE_TOP + PAD_HALF[2] + .014 - (.014 - clearance) * ramp(time, .23, .57)
    height += .27 * ramp(time, 1.27, 2.38)
    opening = .012 - (.012 - closed_half_gap) * ramp(time, .65, 1.17)
    offset = PAD_HALF[0] + opening
    left = np.array([[x - offset, .011, height, 0., 0., 0., 1.],
                     [x + offset, .011, height, 0., 0., 0., 1.]], dtype=np.float32)
    if grippers == 1:
        return left
    right = left.copy()
    right[:, 0] = SIDE - right[:, 0]
    return np.concatenate((left, right))


def build(wp, newton, device, *, grippers, approach, clearance, closed_half_gap):
    builder = newton.ModelBuilder(gravity=(0., 0., -9.81))
    pad = newton.ModelBuilder.ShapeConfig(ke=1e4, kd=10., mu=3.5)
    table = newton.ModelBuilder.ShapeConfig(ke=1e4, kd=10., mu=.35**2 / 3.5)
    builder.add_shape_box(-1, xform=wp.transform((.09, .09, .10), wp.quat_identity()),
                          hx=.30, hy=.30, hz=.10, cfg=table, color=(.44, .49, .56), label='table')
    for index, pose in enumerate(fingertip_poses(0., grippers, approach, clearance, closed_half_gap)):
        body = builder.add_body(xform=wp.transform(wp.vec3(*pose[:3]), wp.quat_identity()),
                                is_kinematic=True, label=f'finger_{index}')
        color = (.96, .56, .18) if index < 2 else (.92, .37, .31)
        builder.add_shape_box(body, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2],
                              cfg=pad, color=color, label=f'pad_{index}')
    builder.add_cloth_grid(pos=wp.vec3(0., 0., TABLE_TOP + RADIUS), rot=wp.quat_identity(),
                           vel=wp.vec3(0.), dim_x=RESOLUTION, dim_y=RESOLUTION,
                           cell_x=SIDE / RESOLUTION, cell_y=SIDE / RESOLUTION, mass=.012 / (RESOLUTION + 1)**2,
                           tri_ke=420., tri_ka=420., tri_kd=.006, edge_ke=.000035, edge_kd=.000006,
                           particle_radius=RADIUS, label='cloth', color=(.14, .52, .86))
    builder.color()
    model = builder.finalize(device=device)
    model.soft_contact_ke = 1e4
    model.soft_contact_kd = 10.
    model.soft_contact_mu = 3.5
    return model


def measure(particles, poses, times, faces, corners):
    if not (np.isfinite(particles).all() and np.isfinite(poses).all()):
        return dict(pickup_pass=False, failure='nonfinite trajectory')
    hold = times >= HOLD_START
    center = poses[..., :3].reshape(len(poses), len(corners), 2, 3).mean(2)
    center[..., 2] -= PAD_HALF[2]
    relative = np.abs(particles[:, None] - poses[:, :, None, :3]) - PAD_HALF
    signed_distance = np.linalg.norm(relative.clip(0.), axis=-1) + np.minimum(relative.max(-1), 0.)
    patch = np.linalg.norm(particles[0, None, :, :2] - particles[0, corners, None, :2], axis=-1) < .035
    active = ((signed_distance <= RADIUS) & np.repeat(patch, 2, axis=0)[None]).any(-1)
    triangles = particles[:, faces].astype(np.float64)
    edges = triangles[:, :, 1:] - triangles[:, :, :1]
    area = np.linalg.norm(np.cross(edges[:, :, 0], edges[:, :, 1]), axis=-1)
    area_ratio = area / area[:1]
    rest = edges[0]
    normalized = np.linalg.solve(np.linalg.cholesky(rest @ rest.swapaxes(-1, -2))[None], edges)
    stretch = np.sqrt(np.linalg.eigvalsh(normalized @ normalized.swapaxes(-1, -2)).clip(0.))
    lift = particles[-1, corners, 2] - particles[0, corners, 2]
    table_overlap = max(0., TABLE_TOP + PAD_HALF[2] - float(poses[:, :, 2].min()))
    retained = float(active[hold].all(-1).mean())
    whole_cloth_clearance = float(particles[hold, :, 2].min()) - RADIUS - TABLE_TOP
    initial_margin = min(float((particles[0, :, :2] + .21).min()),
                         float((.39 - particles[0, :, :2]).min()))
    return dict(pickup_pass=bool(lift.min() >= .22 and retained >= .9 and initial_margin > 0.
                               and table_overlap <= 1e-6 and whole_cloth_clearance > .005),
                corner_lift_m=lift.tolist(), whole_cloth_clearance_during_hold_m=whole_cloth_clearance,
                final_corner_pad_distance_m=np.linalg.norm(particles[-1, corners] - center[-1], axis=-1).tolist(),
                all_pads_contact_fraction_during_hold=retained,
                maximum_pad_table_overlap_m=table_overlap,
                maximum_cloth_vertex_pad_overlap_during_hold_m=float((RADIUS - signed_distance[hold]).max()),
                initial_cloth_height_range_m=float(np.ptp(particles[0, :, 2])),
                initial_cloth_table_edge_clearance_m=initial_margin,
                minimum_triangle_area_ratio=float(area_ratio.min()),
                minimum_hold_triangle_area_ratio=float(area_ratio[hold].min()),
                maximum_principal_stretch=float(stretch.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    parser.add_argument('--grippers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--approach', choices=('press', 'sweep'), default='sweep')
    parser.add_argument('--clearance', type=float, default=.0013)
    parser.add_argument('--closed-half-gap', type=float, default=.00115)
    args = parser.parse_args()
    if not (0. < args.clearance <= .003 and 0. < args.closed_half_gap < .012):
        parser.error('Use positive pickup clearance and a closed gap below the open gap')
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import warp as wp
    import newton

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    commands = dict(grippers=args.grippers, approach=args.approach, clearance=args.clearance,
                    closed_half_gap=args.closed_half_gap)
    model = build(wp, newton, args.device, **commands)
    pipeline = newton.CollisionPipeline(model, deterministic=True, enable_rigid_soft_full_surface_contact=True)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, iterations=24, integrate_with_external_rigid_solver=False,
        particle_enable_self_contact=True, particle_self_contact_margin=.002, particle_self_contact_gap=.0015,
        particle_vertex_contact_buffer_size=64, particle_edge_contact_buffer_size=128)
    current, next_state = model.state(), model.state()
    control = model.control()
    particles = [current.particle_q.numpy().copy()]
    poses = [fingertip_poses(0., **commands)]
    velocity = np.zeros((model.body_count, 6), np.float32)
    previous = poses[0]
    args.output.mkdir(parents=True, exist_ok=False)
    for index in range(round(DURATION / DT)):
        pose = fingertip_poses((index + 1) * DT, **commands)
        velocity[:, :3] = (pose[:, :3] - previous[:, :3]) / DT
        # Only the kinematic fingertips receive pose commands. VBD owns all cloth vertices.
        for state in (current, next_state):
            state.body_q.assign(pose)
            state.body_qd.assign(velocity)
            state.clear_forces()
        pipeline.collide(current, contacts)
        solver.step(current, next_state, control, contacts, DT)
        current, next_state = next_state, current
        previous = pose
        if (index + 1) % 10 == 0:
            particles.append(current.particle_q.numpy().copy())
            poses.append(current.body_q.numpy().copy())
    particles, poses = np.asarray(particles), np.asarray(poses)
    times = np.arange(len(particles)) / 60
    targets = ((0., 0.), (SIDE, 0.))[:args.grippers]
    corners = [int(np.linalg.norm(particles[0, :, :2] - target, axis=-1).argmin()) for target in targets]
    faces = model.tri_indices.numpy()
    metrics = measure(particles, poses, times, faces, corners)
    np.savez_compressed(args.output / 'trajectory.npz', particle_position=particles, body_pose=poses,
                        physical_time=times, faces=faces, corner_ids=corners)
    result = dict(mode='pure_vbd_kinematic_fingertips', device=args.device, newton_source=source_record(),
                  fixed_cloth_particles=int((model.particle_mass.numpy() == 0).sum()), cloth_attachments=0,
                  dynamics_steps=round(DURATION / DT), physical_seconds=DURATION, **commands, **metrics)
    (args.output / 'run.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
