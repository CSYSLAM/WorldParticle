"""Collect native tangential velocity changes on randomized rigid supports."""
import argparse
import inspect
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=36)
    parser.add_argument('--intervals', type=int, default=42)
    parser.add_argument('--seed', type=int, default=681225)
    parser.add_argument('--proposal-checkpoint', type=Path,
                        help='Pair actual shared-network proposals with the same native starting states')
    parser.add_argument('--on-policy', action='store_true',
                        help='Insert one accepted model step between short native support continuations')
    args = parser.parse_args()
    if args.episodes < 12 or args.intervals < 4:
        parser.error('Independent train, development and held-out episodes required')
    if args.on_policy and args.proposal_checkpoint is None:
        parser.error('On-policy collection requires a shared proposal checkpoint')
    from wp_vbd.newton_source import activate_newton_source, newton_revision
    activate_newton_source()
    import newton
    import numpy as np
    import torch
    import warp as wp
    from wp_vbd import math3d as so3
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_runtime import CollisionOracle
    from wp_vbd.rigid_contact_scene import RigidContactScene, export_model
    from wp_vbd.rigid_support_readout import support_features

    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    args.output.mkdir(parents=True)
    proposal_model = None
    if args.proposal_checkpoint:
        from wp_vbd.mixed_solver import MixedSolver
        saved = torch.load(args.proposal_checkpoint, weights_only=True, map_location='cpu')
        if not saved['model_config'].get('direct_inertial_prediction'):
            raise ValueError('An inertial rigid proposal checkpoint is required')
        proposal_model = MixedSolver(saved['model_config']).eval()
        proposal_model.load_state_dict(saved['model'])
    native_dt = 1 / 1800
    labels = {key: [] for key in ('features', 'budget', 'speed', 'teacher_change', 'episode', 'body', 'dt')}
    meta = []
    for experiment in range(args.episodes):
        rng = np.random.default_rng(args.seed + 1009 * experiment)
        split = ('development' if experiment % 6 == 4 else 'test' if experiment % 6 == 5 else 'training')
        # Offset the stride sequence across groups so every split includes
        # the same four supported physical intervals.
        stride = (3, 6, 9, 15)[(experiment + experiment // 6) % 4]
        dt = native_dt * stride
        builder = newton.ModelBuilder()
        builder.rigid_gap = .004
        ground_material = builder.ShapeConfig(ke=float(rng.uniform(3e4, 1.8e5)), kd=.5,
                                             mu=float(rng.uniform(.18, 1.3)))
        builder.add_ground_plane(cfg=ground_material)
        velocities = []
        materials = []
        coupled = args.on_policy and experiment % 2 == 0
        for index in range(8):
            half = rng.uniform([.025, .019, .014], [.083, .067, .055])
            height = half[2] + rng.uniform(0., .004)
            yaw = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), float(rng.uniform(-math.pi, math.pi)))
            tilt = wp.quat_from_axis_angle(wp.vec3(1., 0., 0.), float(rng.uniform(0., .09)) if index % 3 == 0 else 0.)
            if coupled:
                pair, partner = divmod(index, 2)
                px = .9 * (pair % 2) + (.13 if partner else -.13)
                py = .70 * (pair // 2)
            else:
                px, py = .65 * (index % 4), .65 * (index // 4)
            body = builder.add_body(xform=wp.transform(wp.vec3(px, py, height), yaw * tilt))
            shape = builder.ShapeConfig(density=float(rng.uniform(220., 1750.)),
                                        ke=float(rng.uniform(2e4, 2.3e5)),
                                        kd=float(rng.uniform(0., 3.)),
                                        mu=float(rng.uniform(.08, 1.4)))
            if index % 4 == 3:
                builder.add_shape_cylinder(body, radius=float(half[0]), half_height=float(half[2]), cfg=shape)
            else:
                builder.add_shape_box(body, hx=float(half[0]), hy=float(half[1]), hz=float(half[2]), cfg=shape)
            speed = float(np.exp(rng.uniform(np.log(.018), np.log(1.05))))
            direction = float(rng.uniform(-math.pi, math.pi))
            vx = speed * math.cos(direction)
            if coupled:
                vx = float(rng.uniform(.32, .8)) * (-1 if partner else 1)
            velocities.append([vx, speed * math.sin(direction) * (.25 if coupled else 1.), 0., 0., 0.,
                               float(rng.uniform(-.65, .65))])
            materials.append(dict(body=int(body), half_size_m=half.tolist(), friction=shape.mu,
                                  density=shape.density, stiffness=shape.ke))
        builder.color()
        model = builder.finalize(device='cpu')
        binding = inspect.signature(newton.solvers.SolverVBD).bind(model, iterations=12)
        binding.apply_defaults()
        configuration = {k: v for k, v in binding.arguments.items() if k not in ('model', 'collision_pipeline')}
        solver = newton.solvers.SolverVBD(model, **{**configuration, 'deterministic': wp.DeterministicMode.RUN_TO_RUN})
        values, metadata = export_model(model, configuration, 'randomized_rigid_support', newton, dt)
        scene = RigidContactScene(values, metadata, device='cpu')
        oracle = CollisionOracle(model, scene, wp, newton)
        scene.geometry_oracle = oracle
        if proposal_model is not None:
            scene.metadata.update(rigid_static_support_velocity=True, repair_rigid_overlap=True)
        pipeline = newton.CollisionPipeline(model, deterministic=True)
        contact_store = pipeline.contacts()
        incoming, outgoing = model.state(), model.state()
        control = model.control()
        incoming.body_qd.assign(np.asarray(velocities, dtype=np.float32))

        def read(buffer):
            body = wp.to_torch(buffer.body_q).double()
            q = so3.normalize(body[:, 3:])
            x = body[:, :3] + so3.rotate(q, scene.body_com[:-1])
            rate = wp.to_torch(buffer.body_qd).double()
            world = x.new_zeros(1, 3)
            q = torch.cat((q, q.new_tensor([[0., 0., 0., 1.]])))
            return State(torch.cat((x, world))[None], q[None],
                         torch.cat((rate[:, :3], world))[None], torch.cat((rate[:, 3:], world))[None])

        def write(buffer, state):
            q = state.q[0, :-1]
            origin = state.x[0, :-1] - so3.rotate(q, scene.body_com[:-1])
            wp.to_torch(buffer.body_q).copy_(torch.cat((origin, q), -1))
            wp.to_torch(buffer.body_qd).copy_(torch.cat((state.v[0, :-1], state.omega[0, :-1]), -1))

        count, rejected, rejected_native, history = 0, 0, 0, None
        model_owned, model_owned_samples = False, 0
        initial = read(incoming)
        for interval in range(args.intervals):
            before = read(incoming)
            witnesses = oracle.query(before)
            for _ in range(stride):
                incoming.clear_forces()
                pipeline.collide(incoming, contact_store)
                solver.step(incoming, outgoing, control, contact_store, native_dt)
                incoming, outgoing = outgoing, incoming
            target = read(incoming)
            finite = all(bool(torch.isfinite(getattr(target, key)).all()) for key in ('x', 'q', 'v', 'omega'))
            surface_speed = target.v.norm(dim=-1) + scene.body_radius * target.omega.norm(dim=-1)
            if not finite or not bool((surface_speed <= 20.).all()):
                if not args.on_policy:
                    raise ValueError('Invalid native support state')
                # Drop this label and restore a clean starting state. Keep
                # all examples from the same randomized layout in one split.
                rejected_native += 1
                history = None
                model_owned = False
                write(incoming, initial)
                solver = newton.solvers.SolverVBD(
                    model, **{**configuration, 'deterministic': wp.DeterministicMode.RUN_TO_RUN})
                continue
            if proposal_model is None:
                # Simulate partial friction in the proposal. The endpoint
                # used to measure the desired velocity change stays native.
                retained = target.v.new_tensor(rng.uniform(0., 1.1, size=(1, scene.n, 1)))
                planar_delta = (before.v - target.v) * target.v.new_tensor([1., 1., 0.])
                proposal = State(target.x, target.q, target.v + retained * planar_delta, target.omega)
                initial_depth = witnesses.geometry(scene, before)[-1]
                _, _, _, surface, depth = witnesses.geometry(scene, proposal)
                packet = dict(start_depth=initial_depth, active=depth > 0., surface=surface,
                              normal_load=depth.clamp_min(0.) * witnesses.material)
            else:
                before.history = history
                scene.candidates = witnesses
                with torch.no_grad():
                    proposal, info = proposal_model(scene, before, dt)
                if not bool(info['accepted'].all()):
                    rejected += 1
                    history = None
                    model_owned = False
                    continue
                history = proposal.history
                packet = info['rigid_support_contact']
            tangent, budget, features = support_features(scene, before, proposal, witnesses, packet, dt)
            speed = tangent.norm(dim=-1)
            component = ((proposal.v - target.v) * tangent).sum(-1) / speed.clamp_min(1e-20)
            admitted = (speed > 2e-4) & (budget > 1e-6)
            if bool(admitted.any()):
                count += int(admitted.sum())
                if model_owned:
                    model_owned_samples += int(admitted.sum())
                labels['features'].append(features[admitted])
                labels['budget'].append(budget[admitted].float())
                labels['speed'].append(speed[admitted].float())
                labels['teacher_change'].append(component[admitted].float())
                labels['episode'].append(torch.full((int(admitted.sum()),), experiment, dtype=torch.long))
                labels['body'].append(torch.where(admitted)[1])
                labels['dt'].append(speed[admitted].float().new_full((int(admitted.sum()),), dt))
            # Establish native contact first. Alternate a model step and a
            # finite native continuation to keep short off-trajectory inputs
            # without collecting long runs after their support has collapsed.
            model_owned = args.on_policy and interval >= 6 and not model_owned
            if model_owned:
                write(incoming, proposal)
        meta.append(dict(episode=experiment, split=split, samples=count, bodies=materials,
                         native_steps=stride*args.intervals, dt=dt, ground_friction=ground_material.mu,
                         rejected_proposals=rejected, rejected_native_targets=rejected_native,
                         model_owned_samples=model_owned_samples, body_pair_contacts_authored=coupled))
        print(json.dumps({'episode': experiment, 'split': split, 'samples': count, 'dt': dt}), flush=True)
    data = {key: torch.cat(value) for key, value in labels.items()}
    torch.save(data, args.output / 'native_support.pt')
    report = dict(status='COMPLETE', revision=newton_revision(), native_dt=native_dt, episodes=meta, seed=args.seed,
                  native_vbd_steps=sum(x['native_steps'] for x in meta),
                  label_source='Native endpoint tangential velocity.',
                  proposal_source=('model_owned_rollout' if args.on_policy else
                                   'actual_shared_network' if proposal_model is not None else 'interpolated_partial_friction'),
                  official_domino_trajectories=0)
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
