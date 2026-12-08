"""Record an experimental pure-VBD flat cloth pickup with the full Franka."""

import argparse
import inspect
import json
import os
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wp_vbd.franka_cloth_corner_scene import FLAT_OPENING, FLAT_ORIGIN, TABLE_TOP
from wp_vbd.gpu_ownership import claim_cuda
from wp_vbd.newton_source import activate_newton_source, source_record

FPS = 60
REFINEMENT = 14
ITERATIONS = 36
CLOSED_TARGET = .00085
TABLE_GAP = .0017
CONTACT_STIFFNESS = 500.
CONTACT_DAMPING = .5
FINGER_DRIVE_STIFFNESS = 5000.
FAILURE_PHASES = {'excessive_table_contact', 'missed_approach', 'failed_to_grasp', 'lost_grasp'}


def ramp(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


class FingertipGeometry:
    def __init__(self, model, fingers, box_type):
        self.fingers = fingers
        owners = model.shape_body.numpy()
        types = model.shape_type.numpy()
        transforms = model.shape_transform.numpy()
        sizes = model.shape_scale.numpy()
        signs = np.asarray(list(product((-1., 1.), repeat=3)))
        self.boxes = []
        for finger in fingers:
            group = []
            for index in np.flatnonzero((owners == finger) & (types == box_type)):
                transform = transforms[index]
                size = sizes[index]
                rotation = Rotation.from_quat(transform[3:])
                vertices = rotation.apply(signs * size) + transform[:3]
                group.append((transform[:3], size, rotation, vertices))
            if not group:
                raise ValueError('Expected Franka finger collision boxes')
            self.boxes.append(group)

    def measure(self, bodies, patch):
        gaps, distances = [], []
        for finger, boxes in zip(self.fingers, self.boxes):
            pose = bodies[finger]
            rotation = Rotation.from_quat(pose[3:])
            points = rotation.apply(patch - pose[:3], inverse=True)
            gap = np.inf
            distance = np.inf
            for centre, extent, box_rotation, vertices in boxes:
                gap = min(gap, (rotation.apply(vertices) + pose[:3])[:, 2].min() - TABLE_TOP)
                local = np.abs(box_rotation.apply(points - centre, inverse=True)) - extent
                signed = np.linalg.norm(local.clip(0.), axis=-1) + np.minimum(local.max(-1), 0.)
                distance = min(distance, signed.min())
            gaps.append(gap)
            distances.append(distance)
        return np.array(gaps), np.array(distances)


class Pickup:
    def __init__(self, scene, geometry, args):
        self.initial = scene.model.particle_q.numpy()
        self.corner = scene.corner_id
        self.patch = scene.patch_ids
        self.geometry = geometry
        self.grasp_xy = FLAT_ORIGIN[:2] + args.offset
        self.xy = self.grasp_xy.copy()
        self.peel = np.asarray(args.peel)
        self.grasp_yaw = args.grasp_yaw
        self.lift_yaw = args.lift_yaw
        self.yaw = 0.
        self.full_lift_seconds = args.lift_seconds
        self.lift_pause = args.lift_pause
        self.closed_target = args.closed_target
        self.settle_seconds = args.settle_seconds
        if self.settle_seconds:
            self.settle_offset = np.zeros(2)
            self.settle_velocity = np.zeros(2)
            self.settle_yaw_offset = 0.
            self.settle_yaw_velocity = 0.
            masses = scene.model.particle_mass.numpy()
            self.mass_weights = masses / masses.sum()
        self.z = TABLE_TOP + .034
        self.opening = FLAT_OPENING
        self.last_gap = .034
        self.phase, self.begin = 'approach', 0.
        self.streak = 0
        self.hold_start = None
        self.lift_base = None

    def transition(self, phase, t):
        self.phase, self.begin = phase, t
        self.streak = 0

    def update(self, t, x, velocity, bodies, body_velocity, force):
        gaps, distances = self.geometry.measure(bodies, x[self.patch])
        corner_rise = float(x[self.corner, 2] - self.initial[self.corner, 2])
        patch_rise = float(np.median(x[self.patch, 2] - self.initial[self.patch, 2]))
        first, second = self.geometry.fingers
        closing_axis = bodies[first, :2] - bodies[second, :2]
        closing_axis /= max(float(np.linalg.norm(closing_axis)), 1e-9)
        inward = (force['finger_on_cloth_N'][:, :2] @ closing_axis) * [-1., 1.]
        table_force = float(force['table_on_finger_N'][:, 2].max())
        clearance = float(gaps.min())

        if self.phase == 'approach':
            self.yaw = self.grasp_yaw * ramp(t / .65)
        if self.phase in ('approach', 'close'):
            desired = TABLE_GAP
            if self.phase == 'approach':
                desired = .034 + (TABLE_GAP - .034) * ramp((t - .25) / 1.55)
            correction = np.clip(.24 * (desired - clearance), -.00028, .0005)
            if table_force > 6.:
                correction = max(correction, .00035)
            self.z = np.clip(self.z + desired - self.last_gap + correction, TABLE_TOP - .002, TABLE_TOP + .035)
            self.last_gap = desired
            if clearance < -.001 or table_force > 40.:
                self.transition('excessive_table_contact', t)

        if self.phase == 'approach':
            near_table = clearance > .0006 and gaps.max() < TABLE_GAP + .00065 and t >= 1.05
            self.streak = self.streak + 1 if near_table else 0
            if self.streak >= 5 and t >= 1.8:
                self.transition('close', t)
            elif t > 3.3:
                self.transition('missed_approach', t)
        elif self.phase == 'close':
            self.opening = FLAT_OPENING + (self.closed_target - FLAT_OPENING) * ramp((t - self.begin) / .54)
            opposing_contact = (inward > .3).all() and (distances < .003).all()
            self.streak = self.streak + 1 if opposing_contact else 0
            if self.streak >= 5 and t - self.begin >= .64:
                self.lift_base = self.z
                self.transition('short_lift', t)
            elif t - self.begin >= 1.45:
                self.transition('failed_to_grasp', t)
        elif self.phase == 'short_lift':
            self.z = self.lift_base + .04 * ramp((t - self.begin) / .55)
            if t - self.begin >= .68:
                # A loose corner tip can trail the load-bearing patch during pickup.
                caught = corner_rise >= .010 and patch_rise >= .022
                retained = (distances < .002).all() and (inward > .1).all()
                if caught and retained:
                    self.lift_base = self.z
                    self.transition('lift', t)
                else:
                    self.transition('lost_grasp', t)
        elif self.phase == 'lift':
            elapsed = t - self.begin
            progress = elapsed / self.full_lift_seconds
            height_fraction = ramp(progress)
            if self.lift_pause:
                # Stop while the remote edge is still supported by the table.
                # Zero velocity on both sides of the dwell avoids a restart jerk.
                split = .55
                first_leg = self.full_lift_seconds * split
                second_leg = self.full_lift_seconds - first_leg
                resumed = elapsed - first_leg - self.lift_pause
                height_fraction = split * ramp(elapsed / first_leg) + (1. - split) * ramp(resumed / second_leg)
                progress = (elapsed - np.clip(elapsed - first_leg, 0., self.lift_pause)) / self.full_lift_seconds
            self.z = self.lift_base + .23 * height_fraction
            # Peel while the far edge is still supported. Rotate only after
            # the loaded fingers are safely above the tabletop.
            self.xy = self.grasp_xy + self.peel * ramp(progress / .6)
            turn = ramp((progress - .35) / .65)
            self.yaw = self.grasp_yaw + self.lift_yaw * turn
            if elapsed >= self.full_lift_seconds + self.lift_pause:
                if self.settle_seconds:
                    self.settle_center = self.xy.copy()
                    self.settle_yaw = self.yaw
                    self.transition('settle', t)
                else:
                    self.hold_start = t
                    self.transition('hold', t)
        elif self.phase == 'settle':
            # Moving the pinch point with the relative cloth velocity damps
            # the pendulum motion. The centering terms bound the arm motion.
            remaining = self.settle_seconds - (t - self.begin)
            envelope = ramp(remaining / .35)
            cloth_velocity = self.mass_weights @ velocity[:, :2]
            anchor_velocity = body_velocity[[first, second], :2].mean(axis=0)
            acceleration = 5. * envelope * (cloth_velocity - anchor_velocity)
            acceleration -= 100. * self.settle_offset + 18. * self.settle_velocity
            self.settle_velocity = np.clip(self.settle_velocity + acceleration / FPS, -.10, .10)
            self.settle_offset = np.clip(self.settle_offset + self.settle_velocity / FPS, -.018, .018)
            self.xy = self.settle_center + self.settle_offset
            radial = x[:, :2] - self.mass_weights @ x[:, :2]
            tangential = velocity[:, :2] - cloth_velocity
            inertia = self.mass_weights @ np.square(radial).sum(axis=1)
            angular_momentum = self.mass_weights @ (radial[:, 0] * tangential[:, 1] - radial[:, 1] * tangential[:, 0])
            cloth_spin = angular_momentum / max(float(inertia), 1e-7)
            anchor_spin = body_velocity[[first, second], 5].mean()
            yaw_acceleration = 5. * envelope * (cloth_spin - anchor_spin)
            yaw_acceleration -= 100. * self.settle_yaw_offset + 18. * self.settle_yaw_velocity
            self.settle_yaw_velocity = np.clip(self.settle_yaw_velocity + yaw_acceleration / FPS, -.8, .8)
            self.settle_yaw_offset = np.clip(self.settle_yaw_offset + self.settle_yaw_velocity / FPS, -.25, .25)
            self.yaw = self.settle_yaw + np.rad2deg(self.settle_yaw_offset)
            if remaining <= 0.:
                self.hold_start = t
                self.transition('hold', t)

        return dict(phase=self.phase, min_gap_m=clearance, max_gap_m=float(gaps.max()),
                    corner_lift_m=corner_rise, patch_median_lift_m=patch_rise,
                    patch_pad_distances_m=distances.tolist(), opening_m=self.opening,
                    tool_target_z=float(self.z), inward_cloth_force_N=inward.tolist(),
                    tool_target_xy_m=self.xy.tolist(), tool_target_yaw_deg=float(self.yaw),
                    table_reaction_N=table_force)


def native_finger_forces(model, contacts, observations, fingers):
    owners = model.shape_body.numpy()
    table = model.shape_label.index('table')

    def record():
        rigid_count = int(contacts.rigid_contact_count.numpy()[0])
        soft_count = int(contacts.soft_contact_count.numpy()[0])
        rigid = observations.contact_f[:rigid_count].numpy()[:, :3]
        offset = contacts.rigid_contact_max
        soft = observations.contact_f[offset:offset + soft_count].numpy()[:, :3]
        sa = contacts.rigid_contact_shape0.numpy()[:rigid_count]
        sb = contacts.rigid_contact_shape1.numpy()[:rigid_count]
        valid = (sa >= 0) & (sb >= 0)
        soft_owners = owners[contacts.soft_contact_shape.numpy()[:soft_count]]
        # Native rigid rows act on shape A. Native soft rows act on the shape.
        support = [rigid[valid & (owners[sa] == finger) & (sb == table)].sum(0)
                   - rigid[valid & (owners[sb] == finger) & (sa == table)].sum(0) for finger in fingers]
        reaction = [-soft[soft_owners == finger].sum(0) for finger in fingers]
        return dict(table_on_finger_N=np.asarray(support), finger_on_cloth_N=np.asarray(reaction),
                    peak_rigid_contact_force_N=np.linalg.norm(rigid, axis=-1).max(initial=0.))

    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    parser.add_argument('--offset', type=float, nargs=2, default=(.023, .011), metavar=('X', 'Y'))
    parser.add_argument('--peel', type=float, nargs=2, default=(0., 0.), metavar=('DX', 'DY'),
                        help='Horizontal displacement in metres during the first 60 percent of the full lift')
    parser.add_argument('--grasp-yaw', type=float, default=0., help='Jaw heading in degrees from world X')
    parser.add_argument('--lift-yaw', type=float, default=0., help='Additional heading change in degrees during lift')
    parser.add_argument('--bending', type=float, default=.000035)
    parser.add_argument('--bending-damping', type=float, default=.000006)
    parser.add_argument('--closed-target', type=float, default=CLOSED_TARGET,
                        help='Per-finger prismatic position target after closing, in metres')
    parser.add_argument('--pad-span', type=float,
                        help='Fit a pair of 3 mm thick fingertip pads with this span in metres')
    parser.add_argument('--pad-shift', type=float, default=0.,
                        help='Shift both fitted pads along the grip span, in metres')
    parser.add_argument('--bend-axis', type=float, nargs=2, metavar=('ANGLE_DEG', 'STIFFNESS'),
                        help='Crease direction in the rest cloth and its bending stiffness')
    parser.add_argument('--self-friction', type=float, help='Cloth-on-cloth friction, with cloth/rigid pair values held fixed')
    parser.add_argument('--table-friction', type=float, default=.55,
                        help='Effective friction between the cloth and table')
    parser.add_argument('--lift-seconds', type=float, default=1.35)
    parser.add_argument('--lift-pause', type=float, default=0., help='Seconds of dwell 55 percent through the full lift')
    parser.add_argument('--settle-seconds', type=float, default=0.,
                        help='Seconds of bounded arm feedback after lift to damp swing and rotation before hold')
    parser.add_argument('--frames', type=int, default=360)
    args = parser.parse_args()
    values = [*args.offset, *args.peel, args.grasp_yaw, args.lift_yaw, args.bending, args.lift_seconds, args.lift_pause]
    if not np.isfinite(values).all() or min(args.bending, args.lift_seconds, args.frames) <= 0 or args.lift_pause < 0:
        parser.error('Use finite offsets, positive bending, lift duration and frame count, and a nonnegative lift pause')
    if args.self_friction is not None and (not np.isfinite(args.self_friction) or args.self_friction <= 0.):
        parser.error('Use a finite positive cloth self-friction coefficient')
    if not 0. <= args.table_friction < float('inf'):
        parser.error('Use a finite nonnegative table-friction coefficient')
    if args.bend_axis is not None and (not np.isfinite(args.bend_axis).all() or args.bend_axis[1] < 0.):
        parser.error('Use a finite bend-axis angle and finite nonnegative stiffness')
    if not 0. <= args.bending_damping < float('inf') or not 0. <= args.closed_target < FLAT_OPENING:
        parser.error('Use finite nonnegative bending damping and a closed target below the open position')
    if args.pad_span is not None and (not np.isfinite(args.pad_span) or args.pad_span <= 0.):
        parser.error('Use a finite positive pad span')
    if (not np.isfinite(args.pad_shift) or (args.pad_shift and args.pad_span is None)
            or abs(args.pad_shift) > (args.pad_span or .022) / 2):
        parser.error('A shifted pad must be specified and must span its mounting point')
    if not 0. <= args.settle_seconds < float('inf'):
        parser.error('Use a finite nonnegative settle duration')

    os.environ.setdefault('WP_VBD_NEWTON_ROOT', str(ROOT / '.local/newton_pinned_25298'))
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import newton
    import torch
    import warp as wp
    from wp_vbd.franka_cloth_corner_scene import build

    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    on_cuda = args.device.startswith('cuda')
    if on_cuda:
        stream = wp.Stream(args.device)
        wp.set_stream(stream)
        torch.cuda.set_stream(wp.stream_to_torch(stream))

    cloth = dict(friction=3.5, table_friction=args.table_friction, resolution=24, rest_shape='flat', membrane=420.,
                 bending=args.bending, membrane_damping=.004, bending_damping=args.bending_damping,
                 cloth_self_friction=args.self_friction, directional_bending=args.bend_axis,
                 flat_finger_pad=.003 if args.pad_span is not None else 0., flat_pad_span=args.pad_span or .022,
                 flat_pad_shift=args.pad_shift)
    scene = build(wp, newton, device=args.device, grasp_style='flat_press', **cloth)
    initial_orientation = Rotation.from_quat(scene.helper.targets[0, 3:7])
    model = scene.model
    fingers = [i for i, label in enumerate(model.body_label) if 'finger' in label]
    finger_joints = [i for i, label in enumerate(model.joint_label) if 'finger_joint' in label]
    if len(fingers) != 2 or len(finger_joints) != 2:
        raise ValueError('Expected two Franka fingers with their original prismatic joints')
    # Drive both prismatic joints toward the same position. Keep the URDF
    # bodies, inertia, limits and collision geometry in the dynamics solve.
    wp.to_torch(model.joint_mimic_joint)[finger_joints] = -1
    wp.to_torch(model.joint_target_ke)[-2:].fill_(FINGER_DRIVE_STIFFNESS)
    model.soft_contact_ke = CONTACT_STIFFNESS
    model.soft_contact_kd = CONTACT_DAMPING
    finger_shapes = np.flatnonzero(np.isin(model.shape_body.numpy(), fingers)).tolist()
    wp.to_torch(model.shape_material_ke)[finger_shapes] = CONTACT_STIFFNESS
    wp.to_torch(model.shape_material_kd)[finger_shapes] = CONTACT_DAMPING

    geometry = FingertipGeometry(model, fingers, int(newton.GeoType.BOX))
    pickup = Pickup(scene, geometry, args)
    options = dict(iterations=ITERATIONS, integrate_with_external_rigid_solver=False,
                   particle_enable_self_contact=True, rigid_soft_contact_use_log_barrier=True,
                   rigid_joint_linear_ke=2e5, rigid_joint_angular_ke=2e5,
                   rigid_joint_linear_kd=18., rigid_joint_angular_kd=18. * .02,
                   rigid_body_contact_buffer_size=64,
                   rigid_body_particle_contact_buffer_size=4096 if args.pad_span is not None else 1024,
                   particle_self_contact_margin=.002, particle_self_contact_gap=.0015,
                   particle_vertex_contact_buffer_size=64, particle_edge_contact_buffer_size=128)
    pipeline = newton.CollisionPipeline(model, deterministic=True, enable_rigid_soft_full_surface_contact=True)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverVBD(model, **options)
    observation = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
    read_forces = native_finger_forces(model, contacts, observation, fingers)
    args.output.mkdir(parents=True, exist_ok=False)

    def step_frame():
        for index in range(REFINEMENT):
            current, following = (scene.state_0, scene.state_1) if index % 2 == 0 else (scene.state_1, scene.state_0)
            current.clear_forces()
            following.clear_forces()
            pipeline.collide(current, contacts)
            solver.step(current, following, scene.control, contacts, 1. / (FPS * REFINEMENT),
                        observables=observation if index == REFINEMENT - 1 else None)

    def sample():
        state = scene.state_0
        return tuple(value.numpy().copy() for value in (state.particle_q, state.particle_qd, state.body_q,
                                                        state.body_qd, scene.control.joint_target_q))

    frames = [sample()]
    feedback, reactions = [], []
    force = dict(finger_on_cloth_N=np.zeros((2, 3)), table_on_finger_N=np.zeros((2, 3)))
    graph = None
    for index in range(args.frames + 1):
        row = pickup.update(index / FPS, *frames[-1][:4], force)
        feedback.append(row)
        if index % 60 == 0 or (index and row['phase'] != feedback[-2]['phase']):
            print(f"frame {index}: {row['phase']}, corner lift {row['corner_lift_m'] * 100.:.1f} cm",
                  flush=True)
        if index == args.frames or pickup.phase in FAILURE_PHASES:
            break
        helper = scene.helper
        helper.pos_obj.set_target_position(0, wp.vec3(*pickup.xy, pickup.z))
        if args.grasp_yaw or args.lift_yaw or args.settle_seconds:
            rotation = Rotation.from_euler('z', pickup.yaw, degrees=True) * initial_orientation
            helper.rot_obj.set_target_rotation(0, wp.vec4(*rotation.as_quat()))
        helper.ik_solver.step(helper.ik_joint_q, helper.ik_joint_q, iterations=12)
        target = wp.to_torch(helper.ik_joint_q)[0]
        target[-2:] = pickup.opening
        wp.to_torch(scene.control.joint_target_q).copy_(target)
        if index < 2 or not on_cuda:
            step_frame()
        else:
            if graph is None:
                with wp.ScopedCapture() as capture:
                    step_frame()
                graph = capture.graph
            wp.capture_launch(graph)
        frames.append(sample())
        force = read_forces()
        reactions.append({key: value.tolist() for key, value in force.items()})

    positions, velocities, bodies, body_velocities, targets = map(np.asarray, zip(*frames))
    times = np.arange(len(frames)) / FPS
    np.savez_compressed(args.output / 'trajectory.npz', particle_position=positions, particle_velocity=velocities,
                        body_pose=bodies, body_velocity=body_velocities, motor_target=targets,
                        faces=model.tri_indices.numpy(), particle_rest=positions[0],
                        particle_material_rest=scene.material_rest, physical_time=times)
    bindings = inspect.signature(newton.solvers.SolverVBD).bind(model, **options)
    bindings.apply_defaults()
    params = dict(friction=cloth['friction'], table_contact_friction=cloth['table_friction'],
                  cloth_resolution=cloth['resolution'], rest_shape=cloth['rest_shape'],
                  membrane_stiffness=cloth['membrane'], bending_stiffness=cloth['bending'],
                  membrane_damping=cloth['membrane_damping'], bending_damping=cloth['bending_damping'],
                  cloth_self_friction=cloth['cloth_self_friction'], directional_bending=cloth['directional_bending'],
                  flat_finger_pad=cloth['flat_finger_pad'], flat_pad_span=cloth['flat_pad_span'],
                  flat_pad_shift=cloth['flat_pad_shift'])
    summary = dict(status='COMPLETE' if pickup.phase == 'hold' else 'INTERRUPTED',
                   mode='continuous_pure_vbd_teacher', scene='research.franka_cloth_corner',
                   grasp_style='flat_press', fold_profile='corner', device=args.device, newton_source=source_record(),
                   warp_deterministic_mode=wp.config.deterministic.name,
                   learning_enabled=False, nn_backbone_calls=0, motor_targets_only=True,
                   mimic_disabled=True, full_surface_contacts=True, stage=pickup.phase,
                   target_xy_offset_m=args.offset, lift_duration_s=args.lift_seconds, lift_pause_s=args.lift_pause,
                   sway_settle_duration_s=args.settle_seconds,
                   hold_start_s=pickup.hold_start,
                   peel_displacement_m=args.peel, grasp_yaw_deg=args.grasp_yaw, lift_yaw_deg=args.lift_yaw,
                   closed_target_m=args.closed_target,
                   corner_id=scene.corner_id, grasp_patch_ids=scene.patch_ids.tolist(),
                   frames_completed=len(frames) - 1, physical_seconds=float(times[-1]), physical_dt=1. / FPS,
                   reference_iterations=ITERATIONS, reference_refinement=REFINEMENT,
                   native_dynamics_calls=(len(frames) - 1) * REFINEMENT,
                   minimum_finger_table_gap_m=min(row['min_gap_m'] for row in feedback),
                   final_corner_lift_m=feedback[-1]['corner_lift_m'],
                   contact_stiffness=CONTACT_STIFFNESS, contact_damping=CONTACT_DAMPING,
                   gripper_drive_stiffness=FINGER_DRIVE_STIFFNESS, physical_parameters=params,
                   maximum_sampled_rigid_contact_force_N=max((row['peak_rigid_contact_force_N'] for row in reactions), default=0.),
                   solver_configuration={k: v for k, v in bindings.arguments.items()
                                         if k not in ('model', 'collision_pipeline')})
    for name, value in [('run', summary), ('feedback', feedback), ('forces', reactions)]:
        (args.output / f'{name}.json').write_text(json.dumps(value, indent=2) + '\n')
    return 0 if summary['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    raise SystemExit(main())
