"""Collect causally matched VBD contact geometry and final-iterate wrenches offline."""

import argparse
import copy
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from wp_vbd import math3d as so3
from wp_vbd.contact_impulse import impulse_rows
from wp_vbd.data import State

SPLITS = ('train', 'validation', 'test')
FIELDS = ('features', 'mu', 'target', 'world_scale', 'vertical', 'role', 'group', 'step')
MOMENTUM_FIELDS = ('material_delta_p', 'observable_material_impulse', 'material_dt', 'material_clip')


def valid_rigid_witnesses(contacts, wp):
    count = int(wp.to_torch(contacts.rigid_contact_count)[0])
    normals = wp.to_torch(contacts.rigid_contact_normal)[:count]
    bad = ~torch.isfinite(normals).all(-1) | ((normals.square().sum(-1) - 1.).abs() >= 1e-5)
    if not bool(bad.any()):
        return contacts, 0
    # Preserve the exact source buffers for VBD. An invalid geometric witness
    # cannot train a directional contact response, so omit it from the tape.
    offered = copy.copy(contacts)
    offered.rigid_contact_shape0 = wp.clone(contacts.rigid_contact_shape0)
    wp.to_torch(offered.rigid_contact_shape0)[:count].masked_fill_(bad, -1)
    return offered, int(bad.sum())


def state_from_native(model, native, scene, wp):
    n = model.particle_count
    x, q = scene.rest_x[None].clone(), scene.rest_q[None].clone()
    v, omega = torch.zeros_like(x), torch.zeros_like(x)
    pose, rate = (wp.to_torch(getattr(native, field)).double() for field in ('body_q', 'body_qd'))
    q[:, n:scene.world] = so3.normalize(pose[:, 3:])
    x[:, n:scene.world] = pose[:, :3] + so3.rotate(q[:, n:scene.world], scene.body_com[n:scene.world])
    v[:, n:scene.world], omega[:, n:scene.world] = rate[:, :3], rate[:, 3:]
    if n:
        x[:, :n] = wp.to_torch(native.particle_q)
        v[:, :n] = wp.to_torch(native.particle_qd)
    return State(x, q, v, omega)


def collect_steps(model, scene, solver, pipeline, initial, control, state_count, dt, wp, newton, *,
                  soft=False, target=None, groups=None):
    from wp_vbd.rigid_collision import RigidContacts
    if soft:
        from wp_vbd.surface_joint_collision import SurfaceJointContacts
        snapshot = lambda c: SurfaceJointContacts.snapshot(model, c, wp, newton)
    else:
        snapshot = lambda c: RigidContacts.snapshot(model, c, wp)
    start, end = initial, model.state()
    contacts = pipeline.contacts()
    force_kind = solver.ObservableKind.CONTACT_F
    observable = solver.observables(contacts=contacts, kinds={force_kind})
    output = {key: [] for key in FIELDS}
    momentum = {key: [] for key in MOMENTUM_FIELDS} if soft else {}
    if soft and not bool(scene.movable[:model.particle_count].all()):
        raise ValueError('Material momentum accounting requires an unpinned body')
    invalid = 0
    for step in range(state_count):
        if target is not None:
            target(step, control)
        start.clear_forces()
        pipeline.collide(start, contacts)
        state = state_from_native(model, start, scene, wp)
        owned, omitted = valid_rigid_witnesses(contacts, wp)
        invalid += omitted
        rows = impulse_rows(scene, state, snapshot(owned), dt, soft_offset=contacts.rigid_contact_max)
        solver.step(start, end, control, contacts, dt, observables=observable)
        # Both exported wrench types act on endpoint zero. Our head and
        # normal point toward endpoint one (the material point in soft rows).
        force = -wp.to_torch(observable.contact_f)[rows.source_slots, :3].double()
        if soft:
            n = model.particle_count
            velocity = wp.to_torch(end.particle_qd).double()
            gravity = scene.gravity.reshape(-1, 3)[0]
            actual = (scene.mass[:n, None] * (velocity - state.v[0, :n] - dt * gravity)).sum(0)
            momentum['material_delta_p'].append(actual.cpu().numpy())
            momentum['observable_material_impulse'].append((dt * force[rows.soft].sum(0)).cpu().numpy())
            momentum['material_dt'].append(dt)
            momentum['material_clip'].append(0)
        local = torch.einsum('ri,rij->rj', force, rows.basis)
        scale = dt * rows.inverse_mass[0]
        reference = local * scale[:, None]
        negative = reference[:, 0] < -1e-5
        if bool(negative.any()) or not bool(torch.isfinite(reference).all()):
            raise ValueError(f'Inconsistent native force orientation or nonfinite label at step {step}: '
                             f'{int(negative.sum())} rows, min {float(reference[:, 0].min())}')
        physical = (rows.weights.abs() * scene.movable[rows.owners]).sum(-1) > 0
        # Keep all physical witnesses so grouped loads count predicted force
        # even when the native constitutive law left a candidate unloaded.
        retain = physical
        if soft:
            retain &= rows.soft
            role = torch.where(scene.movable[rows.owners[:, 0]], 2, 3)
            group = torch.zeros_like(role)
        else:
            floor = (rows.owners[:, :2] == scene.world).any(-1)
            role = (~floor).long()
            pair_owner = torch.where(rows.owners[:, 0] == scene.world, rows.owners[:, 1], rows.owners[:, 0])
            group = groups[pair_owner.clamp_max(len(groups) - 1)]
        for key, data in zip(FIELDS, (rows.features[0], rows.mu, reference, rows.inverse_mass[0].reciprocal(),
                                      rows.basis[:, 2], role, group, torch.full_like(role, step)), strict=True):
            output[key].append(data[retain].cpu().numpy())
        start, end = end, start
    if invalid:
        print(f'Omitted {invalid} invalid rigid witnesses over {state_count} native steps', flush=True)
    return ({key: np.concatenate(items) for key, items in output.items()} |
            {key: np.asarray(items) for key, items in momentum.items()})


def rigid_fixture(split, wp, newton, groups_per_split, *, reference=True, witness_padding=0.):
    from wp_vbd.rigid_contact_scene import RigidContactScene, export_model
    from train_rigid_plane_readout import PRIMITIVES

    rng = np.random.default_rng({'train': 7323, 'validation': 9127, 'test': 14281}[split])
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.ke = 3e6
    builder.default_shape_cfg.kd = 8e3
    floor = builder.add_ground_plane()
    shape_pairs, group_ids, velocities = [], [], []
    for group in range(groups_per_split):
        shapes = []
        center = (group % 8 * 5., group // 8 * 5.)
        for i in range(2):
            name, axes, dims = PRIMITIVES[int(rng.integers(len(PRIMITIVES)))]
            dimensions = np.asarray(dims) * rng.uniform(.3, .85, len(dims))
            if name == 'capsule':
                radius = float(dimensions.sum())
            elif name in ('sphere', 'ellipsoid'):
                radius = float(dimensions.max())
            else:
                radius = float(np.linalg.norm(dimensions))
            angles = rng.uniform(-.55, .55, 3)
            rotation = wp.quat_rpy(*angles)
            x_offset = (-1 if i == 0 else 1) * (radius + .12)
            location = wp.vec3(center[0] + x_offset, center[1], radius + rng.uniform(.18, .45))
            body = builder.add_body(xform=wp.transform(location, rotation))
            cfg = builder.ShapeConfig(density=rng.uniform(600., 1500.), mu=rng.uniform(.25, 1.25),
                                      ke=10**rng.uniform(5.8, 7.), kd=10**rng.uniform(2.5, 4.5))
            shape = getattr(builder, 'add_shape_' + name)(body, cfg=cfg, **dict(zip(axes, dimensions, strict=True)))
            shape_pairs.append((floor, shape))
            shapes.append(shape)
            velocities.append([(-1)**i * rng.uniform(.8, 2.6), rng.uniform(-.35, .35),
                               rng.uniform(-.55, .1), *rng.uniform(-4., 4., 3)])
            group_ids.append(group)
        shape_pairs.append(tuple(shapes))
    builder.color()
    model = builder.finalize()
    if witness_padding:
        # The student can use a larger detection-only envelope without
        # changing the native teacher's physical shape or contact margins.
        if reference:
            raise ValueError('Expanded detection is only used by the student')
        model.shape_gap.assign(model.shape_gap.numpy() + witness_padding)
    config = inspect.signature(newton.solvers.SolverVBD).bind(model, iterations=10)
    config.apply_defaults()
    cfg = {key: value for key, value in config.arguments.items() if key not in ('model', 'collision_pipeline')}
    dt = .004
    values, metadata = export_model(model, cfg, 'randomized_rigid_pair_impacts', newton, dt)
    scene = RigidContactScene(values, metadata, str(model.device))
    solver = (newton.solvers.SolverVBD(model, **dict(cfg, deterministic=wp.DeterministicMode.RUN_TO_RUN))
              if reference else None)
    pairs = wp.array(sorted(shape_pairs), dtype=wp.vec2i, device=model.device)
    pipeline = newton.CollisionPipeline(model, broad_phase='explicit', deterministic=True, shape_pairs_filtered=pairs)
    start = model.state()
    start.body_qd.assign(np.asarray(velocities, dtype=np.float32))
    return model, scene, solver, pipeline, start, torch.as_tensor(group_ids, device=scene.device), dt


def rigid_data(split, wp, newton, groups_per_split, step_count):
    model, scene, solver, pipeline, start, groups, dt = rigid_fixture(split, wp, newton, groups_per_split)
    data = collect_steps(model, scene, solver, pipeline, start, model.control(), step_count, dt, wp, newton,
                         groups=groups)
    print(f'Rigid {split} scenes={groups_per_split} rows={len(data["mu"])}', flush=True)
    return data


def franka_clip(path, wp, newton, steps, index):
    from wp_vbd.franka_reference_data import rebuild
    from wp_vbd.reference_mimic_relaxation import ReferenceMimicRelaxation

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata']))
        record = {key: archive[key] for key in archive if key.startswith(('source__', 'source_geometry'))}
        trajectory = {k: archive[k] for k in ('x', 'q', 'v', 'omega', 'input_joint_target')}
    run, policy = metadata['source_run'], metadata['source_run']['solver_parameters']
    dt = run['physical_dt']
    example, scene = rebuild(run, record, wp, newton, str(wp.get_device()))
    model = example.model
    solver = newton.solvers.SolverVBD(model, **run['solver_configuration'])
    pipeline = newton.CollisionPipeline(model, deterministic=True, enable_rigid_soft_full_surface_contact=True)
    initial = model.state()
    steps = min(steps, len(trajectory['x']) - 1)
    head = min(int(index), len(trajectory['x']) - 1 - steps)
    n = model.particle_count
    xyz, q, v, omega = (torch.from_numpy(trajectory[k][head]) for k in ('x', 'q', 'v', 'omega'))
    rotation = q[n:scene.world]
    origin = xyz[n:scene.world] - so3.rotate(rotation, scene.body_com[n:scene.world].cpu())
    initial.particle_q.assign(xyz[:n].float().numpy())
    initial.particle_qd.assign(v[:n].float().numpy())
    initial.body_q.assign(torch.cat((origin, rotation), -1).float().numpy())
    initial.body_qd.assign(torch.cat((v[n:scene.world], omega[n:scene.world]), -1).float().numpy())
    joint_index = scene.joint_spec.target_index.cpu().numpy()
    valid = joint_index >= 0
    raw = model.joint_target_q.numpy().copy()

    def target(step, control):
        raw[joint_index[valid]] = trajectory['input_joint_target'][head + step][valid]
        control.joint_target_q.assign(raw)

    period = run['solver_configuration']['iterations'] if policy['offline_reference_mimic_schedule'] == 'final_iteration' else 1
    with ReferenceMimicRelaxation(policy['offline_reference_mimic_relaxation'], projection_interval=period):
        return collect_steps(model, scene, solver, pipeline, initial, model.control(), steps, dt, wp, newton,
                             soft=True, target=target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('rigid', 'franka'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--recovery-root', type=Path, default=ROOT / 'outputs/panel_flow_next')
    parser.add_argument('--steps', type=int, default=140)
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    if args.steps <= 0 or len(set(args.splits)) != len(args.splits):
        parser.error('A positive native horizon and unique splits are required')
    from wp_vbd.newton_source import activate_newton_source, newton_revision
    from wp_vbd.gpu_ownership import claim_cuda
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import warp as wp
    import newton

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    torch.set_num_threads(1)
    result, manifest = {}, {}
    for split, count in zip(SPLITS, (60, 16, 24), strict=True):
        if split not in args.splits:
            continue
        if args.family == 'rigid':
            result[split] = rigid_data(split, wp, newton, count, args.steps)
            manifest[split] = {'scenes': count, 'rows': len(result[split]['mu'])}
            continue
        separate = {'train': ('nominal', 'soft'), 'validation': ('nominal',), 'test': ('firm',)}
        subset = 'training' if split == 'train' else 'development'
        paths = [p for material in separate[split]
                 for p in sorted((args.recovery_root / f'franka_transition_native_{material}').glob(f'*_{subset}_*.npz'))]
        selections = [(path, 4 + group % 5 * 7) for group, path in enumerate(paths)]
        if split == 'validation':
            selections = [(path, index) for path, index in selections if path.stem.endswith(('094', '143'))]
        if split == 'test':
            authored = ROOT / '.local/franka_v310/franka_grasp_causal_h600.npz'
            # The authored reference begins at command time 1.3 seconds.
            # Sample table support, the first lift, and airborne holding.
            selections.extend((authored, index) for index in (180, 370, 460, 485, 515, 565, 780, 1250))
        if not paths:
            raise ValueError(f'No recovery clips for split {split}')
        datasets = []
        for group, (path, index) in enumerate(selections):
            data = franka_clip(path, wp, newton, args.steps, index=index)
            data['group'].fill(group)
            data['material_clip'].fill(group)
            datasets.append(data)
            print(f'Franka {split} {path.name} rows={len(data["mu"])}', flush=True)
        result[split] = {key: np.concatenate([data[key] for data in datasets]) for key in (*FIELDS, *MOMENTUM_FIELDS)}
        manifest[split] = {'clips': len(selections), 'rows': len(result[split]['mu']),
                           'sources': [{'path': str(path), 'initial_step': index} for path, index in selections]}
    if any(not len(data['mu']) for data in result.values()):
        raise ValueError('Every split must have observed native contacts')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **{f'{split}_{key}': array for split, data in result.items() for key, array in data.items()})
    args.output.with_suffix('.json').write_text(json.dumps(
        {'newton_sha': newton_revision(), 'family': args.family, 'requested_steps': args.steps, 'splits': manifest,
         'label': 'endpoint-one approximation from negative native final-iterate endpoint-zero force times dt'},
        indent=2) + '\n')


if __name__ == '__main__':
    main()
