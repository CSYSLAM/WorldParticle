"""Train an impact readout on consecutive native VBD plane-contact states."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from wp_vbd.data import State
from wp_vbd import math3d as so3
from wp_vbd.rigid_contact_scene import RigidContactScene, export_model
from wp_vbd.rigid_plane_readout import RigidPlaneReadout, RigidPlaneGeometry

DEMO = 'basic.example_basic_shapes'
# Height offset in meters, then stiffness, damping and friction multipliers.
TRAIN = ((-.42, .4, .55, .65), (-.25, 1.4, .75, 1.2), (-.14, .8, 1.15, 1.15),
         (.13, 1.6, 1.25, .75), (.27, 1.2, .8, 1.35), (.43, .65, 1.5, .9))
VALID = ((-.32, 1.05, 1.1, .8), (.34, .95, .95, 1.1))
NOMINAL = ((0., 1., 1., 1.),)
HORIZON = 8
RANDOMIZED_SPLITS = {'train': 96, 'validation': 16, 'test': 24}
SEEDS = {'train': 2417, 'validation': 5339, 'test': 8191}
PRIMITIVES = (
    ('sphere', ('radius',), (.5,)),
    ('capsule', ('radius', 'half_height'), (.3, .7)),
    ('ellipsoid', ('rx', 'ry', 'rz'), (.5, .5, .25)),
    ('cylinder', ('radius', 'half_height'), (.4, .6)),
    ('box', ('hx', 'hy', 'hz'), (.5, .35, .25)),
)


def capture(model, scene, geometry, solver, pipeline, start, steps, dt):
    end, control, contacts = model.state(), model.control(), pipeline.contacts()
    poses = [start.body_q.numpy().copy()]
    rates = [start.body_qd.numpy().copy()]
    for _ in range(steps):
        start.clear_forces()
        pipeline.collide(start, contacts)
        solver.step(start, end, control, contacts, dt)
        start, end = end, start
        poses.append(start.body_q.numpy().copy())
        rates.append(start.body_qd.numpy().copy())
    poses, rates = (torch.from_numpy(np.stack(x)).double() for x in (poses, rates))
    poses = F.pad(poses, (0, 0, 0, 1))
    poses[:, -1, 6] = 1.
    rates = F.pad(rates, (0, 0, 0, 1))
    q = so3.normalize(poses[..., 3:])
    state = State(poses[..., :3] + so3.rotate(q, scene.body_com), q, rates[..., :3], rates[..., 3:])
    gap, speed, size, aligned = geometry.normal_coordinates(state)
    tangent = state.v - speed[..., None] * geometry.normal
    symmetric = aligned & (tangent.norm(dim=-1) <= 1e-5) & (state.omega.norm(dim=-1) <= 1e-5)
    ids = torch.where(geometry.eligible)[0]
    return {'gap': gap[:, ids], 'speed': speed[:, ids], 'size': size[0, ids],
            'symmetric': symmetric[:, ids], 'kind': geometry.type_features[ids],
            'coefficients': geometry.material(dt)[ids], 'dimensions': geometry.size[ids],
            'mass': scene.mass[ids], 'acceleration': (scene.gravity @ geometry.normal).expand(len(ids))}


def randomized_assets(split):
    rng = np.random.default_rng(SEEDS[split])
    for _ in range(RANDOMIZED_SPLITS[split]):
        group = []
        for name, axes, nominal in PRIMITIVES:
            scales = np.exp(rng.uniform(np.log(.55), np.log(1.6), len(nominal)))
            dimensions = np.asarray(nominal) * scales
            parameters = dict(zip(axes, dimensions, strict=True))
            support = dimensions.sum() if name == 'capsule' else dimensions[-1]
            group.append((name, parameters, support + rng.uniform(.08, 1.75),
                          rng.uniform(-1.15, .4), rng.uniform(550., 1600.),
                          1e8 * rng.uniform(.2, 2.), 5e5 * rng.uniform(.2, 2.),
                          rng.uniform(.35, 1.55)))
        yield group


def collect_randomized(steps):
    import inspect
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import newton
    import warp as wp

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    dt = .002
    datasets = {}
    for split, count in RANDOMIZED_SPLITS.items():
        groups = list(randomized_assets(split))
        batches = []
        for first in range(0, count, 12):
            assets = groups[first:first + 12]
            builder = newton.ModelBuilder()
            builder.default_shape_cfg.ke = 1e8
            builder.default_shape_cfg.kd = 5e5
            builder.default_shape_cfg.mu = 1.
            plane = builder.add_ground_plane()
            speeds, pairs = [], []
            for i, (name, parameters, height, speed, density, ke, kd, mu) in enumerate(
                    asset for group in assets for asset in group):
                body = builder.add_body(xform=wp.transform(wp.vec3(4. * (i % 8), 4. * (i // 8), height), wp.quat_identity()))
                cfg = builder.ShapeConfig(density=density, ke=ke, kd=kd, mu=mu)
                shape = getattr(builder, 'add_shape_' + name)(body, cfg=cfg, **parameters)
                pairs.append((plane, shape))
                speeds.append(speed)
            builder.color()
            model = builder.finalize()
            signature = inspect.signature(newton.solvers.SolverVBD).bind(model, iterations=5)
            signature.apply_defaults()
            config = {key: value for key, value in signature.arguments.items() if key not in ('model', 'collision_pipeline')}
            values, metadata = export_model(model, config, 'randomized_rigid_plane', newton, dt)
            scene = RigidContactScene(values, metadata, device='cpu')
            geometry = RigidPlaneGeometry(model, scene, newton)
            solver = newton.solvers.SolverVBD(model, **dict(config, deterministic=wp.DeterministicMode.RUN_TO_RUN))
            pipeline = newton.CollisionPipeline(model, broad_phase='explicit', deterministic=True,
                                               shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i, device='cpu'))
            start = model.state()
            velocity = start.body_qd.numpy().copy()
            velocity[:, 2] = speeds
            start.body_qd.assign(velocity)
            record = capture(model, scene, geometry, solver, pipeline, start, steps, dt)
            if len(record['size']) != len(speeds):
                raise RuntimeError('Every randomized body must have centered primitive geometry')
            batches.append({key: (value.reshape(steps + 1, len(assets), len(PRIMITIVES)).transpose(0, 1)
                                  if key in ('gap', 'speed', 'symmetric')
                                  else value.reshape(len(assets), len(PRIMITIVES), *value.shape[1:]))
                            for key, value in record.items()})
            print(f'Native VBD {split} episodes={first + len(assets)}/{count} steps={steps}', flush=True)
        datasets[split] = {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}
    return datasets, dt


def collect(settings, steps):
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import newton
    import warp as wp
    from wp_vbd.official import make_example

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    episodes = []
    for offset, stiffness, damping, friction in settings:
        example, configurations, _ = make_example(DEMO, reference=False, preserve_defaults=True)
        model, dt = example.model, example.sim_dt
        for key, multiplier in (('ke', stiffness), ('kd', damping), ('mu', friction)):
            array = getattr(model, f'shape_material_{key}')
            array.assign(array.numpy() * multiplier)
        values, metadata = export_model(model, configurations[0][1], DEMO, newton, dt)
        scene = RigidContactScene(values, metadata, device='cpu')
        geometry = RigidPlaneGeometry(model, scene, newton)
        ids = torch.where(geometry.eligible)[0]
        if len(ids) != 5:
            raise RuntimeError('Expected the five centered authored primitives')
        pose = example.state_0.body_q.numpy().copy()
        pose[ids.numpy(), 2] += offset
        example.state_0.body_q.assign(pose)
        solver = newton.solvers.SolverVBD(model, **dict(configurations[0][1], deterministic=wp.DeterministicMode.RUN_TO_RUN))
        episode = capture(model, scene, geometry, solver, example.collision_pipeline, example.state_0, steps, dt)
        example.viewer.close()
        episodes.append(episode)
        print(f'Native VBD {len(episodes)}/{len(settings)} offset={offset:+.2f} steps={steps} '
              f'symmetric={int(episode["symmetric"].sum())}/{episode["symmetric"].numel()}', flush=True)
    return {key: torch.stack([episode[key] for episode in episodes]) for key in episodes[0]}, dt


def windows(data, dt):
    gap, speed = (data[key].unfold(1, HORIZON + 1, 1) for key in ('gap', 'speed'))
    symmetric = data['symmetric'].unfold(1, HORIZON + 1, 1).all(-1)
    # Each trajectory contributes its entire first-impact transition and early
    # settling. Thin quiet equilibrium so it cannot dominate the collision loss.
    near = gap[..., 0] + dt * speed[..., 0] < .025
    moving = speed.abs().amax(-1) > .025
    quiet_sample = torch.arange(gap.shape[1])[None, :, None] % HORIZON == 0
    episode, step, body = torch.where(symmetric & near & (moving | quiet_sample))
    if not len(episode):
        raise RuntimeError('No valid consecutive symmetric VBD contact windows')
    result = {'gap': gap[episode, step, body], 'speed': speed[episode, step, body]}
    for name in ('size', 'coefficients', 'kind', 'acceleration'):
        result[name] = data[name][episode, body]
    result['impact'] = speed[episode, step, body, 0] < -.3
    return {key: value.float() if value.is_floating_point() else value for key, value in result.items()}


def rollout(head, batch, dt):
    gap, speed = batch['gap'][:, 0].clamp_min(0.), batch['speed'][:, 0]
    gaps, speeds = [], []
    acceleration = batch['acceleration']
    for _ in range(HORIZON):
        gap, speed = advance(head, gap, speed, acceleration, batch, dt)
        gaps.append(gap)
        speeds.append(speed)
    return torch.stack(gaps, dim=-1), torch.stack(speeds, dim=-1)


def advance(head, gap, speed, acceleration, data, dt):
    if head is not None:
        return head(gap, speed, acceleration, data['size'], data['coefficients'], data['kind'], dt)
    speed = speed + dt * acceleration
    gap = (gap + dt * speed).clamp_min(0.)
    return gap, torch.where(gap > 0., speed, speed.clamp_min(0.))


def loss(prediction, batch):
    gap, speed = prediction
    position_error = (gap - batch['gap'][:, 1:]) / .001
    velocity_error = (speed - batch['speed'][:, 1:]) / .1
    weight = 1. + 3. * batch['impact'][:, None]
    objective = F.smooth_l1_loss(position_error, torch.zeros_like(position_error), reduction='none')
    objective = objective + F.smooth_l1_loss(velocity_error, torch.zeros_like(velocity_error), reduction='none')
    return (objective * weight).mean()


@torch.no_grad()
def metrics(head, batch, dt):
    prediction = rollout(head, batch, dt)
    impact = batch['impact']
    return {'windows': len(impact), 'impact_windows': int(impact.sum()),
            'loss': float(loss(prediction, batch)),
            'gap_mae_m': float((prediction[0] - batch['gap'][:, 1:]).abs().mean()),
            'impact_speed_mae_mps': (float((prediction[1][impact] - batch['speed'][impact, 1:]).abs().mean())
                                    if bool(impact.any()) else None)}


@torch.no_grad()
def continuous_metrics(head, data, dt):
    reference_gap, reference_speed = (data[key].float() for key in ('gap', 'speed'))
    gap, speed = reference_gap[:, 0], reference_speed[:, 0]
    acceleration = data['acceleration'].float()
    # Once a native trajectory rotates or slips, it has left the domain of
    # the one-dimensional readout. Compare the entire symmetric prefix.
    compare = data['symmetric'].cummin(dim=1).values[:, 1:] & (reference_gap[:, 1:] < .025)
    gap_errors, speed_errors = [], []
    for step in range(1, reference_gap.shape[1]):
        gap, speed = advance(head, gap, speed, acceleration, data, dt)
        gap_errors.append((gap - reference_gap[:, step]).abs())
        speed_errors.append((speed - reference_speed[:, step]).abs())
    return {'trajectories_with_contact_samples': int(compare.any(dim=1).sum()),
            'near_contact_samples': int(compare.sum()),
            'near_contact_gap_mae_m': float(torch.stack(gap_errors, dim=1)[compare].mean()),
            'near_contact_speed_mae_mps': float(torch.stack(speed_errors, dim=1)[compare].mean())}


def evaluate(head, batch, data, dt):
    result = {'impact_windows': metrics(head, batch, dt), 'full_trajectories': continuous_metrics(head, data, dt)}
    if head is not None:
        domain = head.covers(data['size'], data['coefficients'], data['kind'].argmax(-1), dt)
        result['trajectories_within_runtime_domain'] = int(domain.sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--updates', type=int, default=300)
    parser.add_argument('--reuse-native', action='store_true')
    parser.add_argument('--randomized', action='store_true', help='Generate independent geometry and initial conditions for each split')
    parser.add_argument('--compare-checkpoint', type=Path, help='Score an earlier readout on the same untouched test trajectories')
    args = parser.parse_args()
    if args.steps < HORIZON or args.updates <= 0:
        parser.error('The step count must cover a full supervision window and updates must be positive')
    if args.compare_checkpoint and not args.randomized:
        parser.error('Checkpoint comparison requires a randomized test split')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(12)
    source = args.output / 'native_impacts.npz'
    splits = ('train', 'validation', 'test', 'nominal') if args.randomized else ('train', 'validation', 'nominal')
    if args.reuse_native:
        with np.load(source) as stored:
            dt = float(stored['dt'])
            data = [{key[len(split) + 1:]: torch.from_numpy(stored[key]) for key in stored
                     if key.startswith(split + '_')} for split in splits]
    elif args.randomized:
        randomized, dt = collect_randomized(args.steps)
        randomized['nominal'], nominal_dt = collect(NOMINAL, args.steps)
        if dt != nominal_dt:
            raise RuntimeError('Randomized trajectories and the official reference timestep differ')
        data = [randomized[split] for split in splits]
    else:
        collected = [collect(settings, args.steps) for settings in (TRAIN, VALID, NOMINAL)]
        data, dt = [record for record, _ in collected], collected[0][1]
    if not args.reuse_native:
        np.savez_compressed(source, dt=dt, **{f'{split}_{key}': value.numpy()
                            for split, record in zip(splits, data, strict=True)
                            for key, value in record.items()})
    batches = {split: windows(record, dt) for split, record in zip(splits, data, strict=True)}
    train, valid, nominal = (batches[split] for split in ('train', 'validation', 'nominal'))
    if not all(bool(batch['impact'].any()) for batch in batches.values()):
        raise RuntimeError('Each split must contain at least one native VBD impact window')
    head = RigidPlaneReadout()
    domain = torch.cat((data[0]['size'][..., None], data[0]['coefficients']), dim=-1)
    kind_order = data[0]['kind'][0].argmax(-1).argsort()
    head.domain_min.copy_(domain[:, kind_order].amin(0))
    head.domain_max.copy_(domain[:, kind_order].amax(0))
    head.trained_dt.fill_(dt)
    # Begin near an inelastic response before learning VBD's normal impulse.
    torch.nn.init.constant_(head.rate[-1].bias, 1.35)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    cold = metrics(head, valid, dt)
    best_loss, best = float('inf'), None
    for update in range(1, args.updates + 1):
        idx = torch.randint(len(train['gap']), (128,))
        batch = {key: value[idx] for key, value in train.items()}
        objective = loss(rollout(head, batch, dt), batch)
        optimizer.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if update % 25 == 0 or update == args.updates:
            score = metrics(head, valid, dt)['loss']
            if score < best_loss:
                best_loss = score
                best = {key: value.detach().clone() for key, value in head.state_dict().items()}
            print(f'update={update} train={float(objective.detach()):.6g} validation={score:.6g}', flush=True)
    head.load_state_dict(best)
    summary = {'dt': dt, 'horizon': HORIZON, 'updates': args.updates, 'native_steps_per_episode': data[0]['gap'].shape[1] - 1,
               'parameters': sum(p.numel() for p in head.parameters()), 'training_windows': len(train['gap']),
               'validation_initial': cold, 'validation': metrics(head, valid, dt),
               'validation_geometric_baseline': metrics(None, valid, dt), 'nominal': metrics(head, nominal, dt),
               'nominal_geometric_baseline': metrics(None, nominal, dt)}
    if args.randomized:
        summary['seeds'] = SEEDS
        summary['primitive_trajectories'] = {split: record['size'].numel() for split, record in zip(splits, data, strict=True)}
        test_data = data[splits.index('test')]
        summary['test'] = evaluate(head, batches['test'], test_data, dt)
        summary['test_geometric_baseline'] = evaluate(None, batches['test'], test_data, dt)
        if args.compare_checkpoint:
            previous = RigidPlaneReadout().eval()
            checkpoint = torch.load(args.compare_checkpoint, map_location='cpu', weights_only=True)
            previous.load_state_dict(checkpoint['model'])
            summary['test_previous_checkpoint'] = evaluate(previous, batches['test'], test_data, dt)
    else:
        summary.update(train_episodes=TRAIN, validation_episodes=VALID, nominal_episodes=NOMINAL)
    torch.save({'schema': 'rigid_plane_readout_v1', 'model': best}, args.output / 'plane.pt')
    (args.output / 'training.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
