"""Audit optional singleton batching on all nine trained rigid/joint datasets."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--component-batch', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, external_inputs, load_sample, controlled_start, loss
    from wp_vbd.rigid_contact_data import load_reference as load_contact, query
    from wp_vbd.general_joint_data import load_reference as load_joint, set_controls, apply_prescribed_input
    from wp_vbd import rigid_contact_system as contact, general_joint_system as joint
    from wp_vbd.mixed_physics import predictor, mass_whitening
    from wp_vbd.mixed_metric import MetricTerm
    from wp_vbd.protected_response import ProtectedCoarse
    from wp_vbd.component_batch import BatchedRigidCoarse
    torch.set_num_threads(1); torch.manual_seed(3101); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'src/wp_vbd').glob('*.py')}
    checkpoint = ROOT / 'checkpoints' / ('shared_joint_batch_v31' if args.component_batch else 'shared_prescribed_v30') / 'shared_strict.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
    slow = MixedSolver(stored['config']['model']).to(args.device).eval(); slow.load_state_dict(stored['model'])
    config = copy.deepcopy(stored['config']['model']); config['general_joint_singleton_fast_path'] = True
    if args.component_batch: config['rigid_component_batch'] = True
    fast = MixedSolver(config).to(args.device).eval(); fast.load_state_dict(stored['model'])
    for model in (slow, fast):
        for name, parameter in model.named_parameters(): parameter.requires_grad_(name.startswith('protected_response.coarse_response.'))
    definitions = [(f'.local/rigid_contact_v21/{name}', False, [160]) for name in ('rigid_contact_128.npz', 'balance_bird_authored.npz', 'domino_spiral_authored.npz', 'basic_shapes_authored.npz')]
    definitions += [
        ('.local/general_joint_v26/basic_joints_authored.npz', True, [0, 160]),
        ('.local/mimic_v27/default_authored.npz', True, [90]),
        ('.local/general_joint_v28/newton_cradle_authored.npz', True, [160]),
        ('.local/contact_observables_v29/conveyor_forces_authored.npz', True, [160]),
        ('.local/prescribed_motion_v30/conveyor_authored.npz', True, [0, 160, 600]),
    ]
    loaded = [(path, is_joint, *(load_joint if is_joint else load_contact)(ROOT / path, wp, newton, args.device), indices) for path, is_joint, indices in definitions]
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in batching audit')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    results = []
    for path, is_joint, scene, states, indices in loaded:
        physics = joint if is_joint else contact
        for index in indices:
            state = select(states, slice(index, index + 1))
            if is_joint:
                set_controls(scene, states, index); state = apply_prescribed_input(scene, state, states, index)
            saved = state.clone(); dt = scene.metadata['dt']; inputs = external_inputs(states, slice(index, index + 1))
            query(scene, state, wp)
            context = physics.begin(scene, state, scene.candidates, dt)
            tx, tq = predictor(scene, state, dt, **inputs)
            residual, metric, rows = physics.system(scene, state, state, tx, tq, context)
            scene.update_graph(context.contacts.owners, rows['active'][0])
            reference = ProtectedCoarse(scene, metric, physics.coarse(scene, state).blocks)
            optimized = BatchedRigidCoarse(scene, metric, physics.coarse(scene, state).blocks) if args.component_batch else ProtectedCoarse(scene, metric, physics.coarse(scene, state).blocks, exact_rigid_singletons=True)
            probe = torch.randn(1, scene.n, 6, 3, device=args.device, dtype=torch.float64)
            operator_error = float((reference(probe) - optimized(probe)).norm() / reference(probe).norm().clamp_min(1e-30))
            assert bool(reference.valid.all() & optimized.valid.all()) and operator_error < 1e-9, (path, index, operator_error)
            w = mass_whitening(scene, state, dt)
            ghost = torch.diag_embed((~scene.dof).double())[None]
            inverse = torch.linalg.inv(w @ metric.diagonal @ w + ghost + 1e-6 * torch.eye(6, device=args.device, dtype=torch.float64))
            physical = -(w @ inverse @ w @ residual[..., None])[..., 0]
            relation = physics.relation_features(scene, state, state, context, rows, torch.ones_like(state.x[..., 0]))
            with torch.no_grad():
                scene.fast_rigid_contact = False; scene.component_batch = False; latent, _ = slow.protected_response.encode(scene, state, physical, inverse, relation, dt)
                scene.fast_rigid_contact = True; scene.component_batch = args.component_batch; batched, _ = fast.protected_response.encode(scene, state, physical, inverse, relation, dt)
                latent_error = float((latent - batched).abs().max()); assert latent_error < 3e-6, (path, index, latent_error)
                before, bd = slow(scene, state, dt, **inputs); after, ad = fast(scene, state, dt, **inputs)
            assert bool(bd['accepted'].all() & ad['accepted'].all()), (path, index)
            differences = {key: float((getattr(before, key) - getattr(after, key)).abs().max()) * (dt if key in ('v', 'omega') else 1.) for key in ('x', 'q', 'v', 'omega')}
            history_error = 0.
            for key, value in (before.history or {}).items():
                other = after.history[key]
                if value.dtype == torch.bool: assert torch.equal(value, other)
                else: history_error = max(history_error, float((value - other).abs().max()))
            assert max([history_error, *differences.values()]) < 3e-6, (path, index, differences, history_error)
            assert all(torch.equal(getattr(saved, key), getattr(state, key)) for key in ('x', 'q', 'v', 'omega'))
            assert all(torch.equal(value, state.history[key]) for key, value in (saved.history or {}).items())
            gradient_error = None
            if is_joint and index == indices[-1]:
                gradients = []
                for model in (slow, fast):
                    model.zero_grad(set_to_none=True); predicted, diagnostic = model(scene, state, dt, **inputs)
                    assert bool(diagnostic['accepted'].all())
                    (predicted.x.square().sum() + predicted.omega.square().sum() * dt**2).backward()
                    vector = torch.cat([p.grad.flatten() for p in model.protected_response.coarse_response.parameters()])
                    assert bool(torch.isfinite(vector).all()); gradients.append(vector.detach())
                torch.testing.assert_close(gradients[0], gradients[1], rtol=2e-4, atol=1e-7)
                gradient_error = float((gradients[0] - gradients[1]).abs().max())
            timing = None
            if scene.metadata.get('prescribed_pose_history') and index == 600:
                samples = {'reference': [], 'batched': []}
                for repeat in range(3):
                    order = [('reference', slow), ('batched', fast)]
                    if repeat % 2: order.reverse()
                    for name, model in order:
                        if args.device.startswith('cuda'): torch.cuda.synchronize()
                        begin = time.perf_counter()
                        with torch.no_grad(): _, diagnostic = model(scene, state, dt, **inputs)
                        if args.device.startswith('cuda'): torch.cuda.synchronize()
                        assert bool(diagnostic['accepted'].all()); samples[name].append(time.perf_counter() - begin)
                timing = {name: float(np.median(values)) for name, values in samples.items()}
            singleton_count = int((optimized.layout.mobile_count == 1).sum()) if getattr(optimized, 'packed', False) else 0 if optimized.singleton_ids is None else len(optimized.singleton_ids)
            result = {'dataset': path, 'index': index, 'coarse_relative_error': operator_error, 'latent_max_difference': latent_error, 'scaled_state_max_differences': differences, 'history_max_difference': history_error, 'shared_head_gradient_max_difference': gradient_error, 'singleton_count': singleton_count, 'component_body_counts': [int(scene.movable[ids].sum()) for ids in scene.interaction_entities], 'fixed_snapshot_operator_seconds_p50': timing}
            results.append(result); print(json.dumps(result), flush=True)
    # Compare a real two-step training objective at known sampled starts.
    # A stationary one-step probe can legitimately have a zero gradient;
    # it cannot prove that the fast path preserves the trainable response.
    training = json.loads((ROOT / 'reports/shared_prescribed_v30/training.json').read_text())
    manifest = json.loads((ROOT / 'reports/shared_prescribed_v30/data_manifest.json').read_text())
    training_probes = []
    for path, is_joint, scene, states, _ in loaded:
        if not is_joint: continue
        row = next(row for row in manifest['current_optimization_scenes'] if row['demo'] == scene.metadata['official_demo'])
        sample = next(sample for sample in training['optimization_samples'] if sample['dataset'] == row['dataset_id'] and sample['gradient_norm'] > 0)
        index = sample['index']; gradients = []; values = []
        for model in (slow, fast):
            model.zero_grad(set_to_none=True); current = select(states, slice(index, index + 1))
            for step in (index, index + 1):
                set_controls(scene, states, step); current = apply_prescribed_input(scene, current, states, step); query(scene, current, wp)
                current, diagnostic = model(scene, current, scene.metadata['dt'], **external_inputs(states, slice(step, step + 1)))
                assert bool(diagnostic['accepted'].all())
            objective = loss(scene, current, select(states, slice(index + 2, index + 3)))
            objective.backward(); values.append(float(objective.detach()))
            vector = torch.cat([p.grad.flatten() for p in model.protected_response.coarse_response.parameters()]).detach()
            assert bool(torch.isfinite(vector).all()); gradients.append(vector)
        assert abs(values[0] - values[1]) < 1e-9
        torch.testing.assert_close(gradients[0], gradients[1], rtol=3e-3, atol=1e-10)
        norms = [float(vector.norm()) for vector in gradients]
        assert min(norms) > 0, (path, index, norms)
        training_probes.append({'demo': row['demo'], 'index': index, 'two_step_losses': values, 'head_gradient_norms': norms, 'maximum_gradient_difference': float((gradients[0] - gradients[1]).abs().max())})
    # Deliberately repeat a mobile owner within one metric row. The missing
    # diagonal cross terms must force that entity back to the sparse energy
    # embedding while other independent singletons may remain batched.
    _, _, scene, states, _ = loaded[-1]
    state = apply_prescribed_input(scene, select(states, slice(160, 161)), states, 160)
    scene.update_graph(torch.empty(0, 2, device=args.device, dtype=torch.long), torch.empty(0, device=args.device, dtype=torch.bool))
    ids = torch.where(scene.movable)[0]; body = int(ids[0]); n = scene.n
    local = torch.eye(6, device=args.device, dtype=torch.float64)[None, None].repeat(1, n, 1, 1)
    repeated_ids = torch.tensor([[body, body]], device=args.device)
    jacobian = torch.randn(1, 1, 2, 2, 6, device=args.device, dtype=torch.float64)
    metric = contact.ContactMetric(local, [MetricTerm(repeated_ids, jacobian, local.new_ones(1, 1, 2))], scene.dof)
    scene._protected_topology = None
    blocks = contact.coarse(scene, state).blocks
    reference = ProtectedCoarse(scene, metric, blocks)
    optimized = BatchedRigidCoarse(scene, metric, blocks) if args.component_batch else ProtectedCoarse(scene, metric, blocks, exact_rigid_singletons=True)
    if args.component_batch: assert optimized.packed and bool(optimized.valid.all())
    else: assert optimized.singleton_ids is not None and body not in optimized.singleton_ids.tolist() and not optimized.all_mobile_singletons
    probe = torch.randn(1, n, 6, 2, device=args.device, dtype=torch.float64)
    diagonal_error = float((metric(probe) - metric.diagonal @ probe).abs().max()); assert diagonal_error > .01
    repeated_error = float((reference(probe) - optimized(probe)).norm() / reference(probe).norm())
    assert repeated_error < 1e-9
    additional = {}
    if args.component_batch:
        old_labels = scene.interaction_id
        scene.interaction_id = 7 + 3 * (old_labels.max() - old_labels)
        renamed = BatchedRigidCoarse(scene, metric, blocks)
        assert bool(renamed.valid.all())
        torch.testing.assert_close(renamed(probe), optimized(probe), atol=1e-12, rtol=1e-12)
        scene.interaction_id = old_labels
        deficient_blocks = list(blocks); plan, columns, *tail = deficient_blocks[0]
        deficient = columns.clone(); deficient[..., 0] = 0
        deficient_blocks[0] = (plan, deficient, *tail)
        rank_fallback = BatchedRigidCoarse(scene, metric, deficient_blocks)
        rank_reference = ProtectedCoarse(scene, metric, deficient_blocks)
        assert not rank_fallback.packed and bool(rank_fallback.valid.all())
        torch.testing.assert_close(rank_fallback(probe), rank_reference(probe), atol=1e-12, rtol=1e-12)
        cross_ids = torch.tensor([[int(ids[0]), int(ids[1])]], device=args.device)
        cross_metric = contact.ContactMetric(local, [MetricTerm(cross_ids, jacobian, local.new_ones(1, 1, 2))], scene.dof)
        scene._protected_topology = None
        invalid_graph = BatchedRigidCoarse(scene, cross_metric, blocks)
        assert not bool(invalid_graph.valid.any()), 'Rank fallback cannot erase a graph ownership rejection'
        additional = {'component_label_renaming_preserves_operator': True, 'rank_deficient_space_uses_original_mgs_without_ridge': True, 'cross_component_metric_with_stale_graph_rejected': True}
    # The new flag is inactive on the ten inherited material/rod contracts.
    manifest = json.loads((ROOT / 'reports/shared_legacy_suite_v25/data_manifest.json').read_text())
    parent = json.loads((ROOT / 'reports/shared_prescribed_v30/checkpoint.json').read_text())
    affected = {scene.metadata['official_demo'] for _, _, scene, _, _ in loaded}
    inherited = []
    for demo in sorted(set(parent['trained_official_demos']) - affected):
        row = next(row for row in manifest['scenes'] if row.get('demo') == demo and row['split'] in ('train', 'train_temporal_prefix_and_validation_suffix'))
        path = ROOT / row['path']; assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        scene, states = load_sample(path, args.device)
        index = int(scene.qualified_starts[0]) if scene.metadata.get('data_layout') == 'teacher_queried_windows_v1' else min(100, len(states['x']) - 2)
        state = controlled_start(scene, select(states, slice(index, index + 1)), states, index)
        with torch.no_grad():
            before, bd = slow(scene, state, scene.metadata['dt'], **external_inputs(states, slice(index, index + 1)))
            after, ad = fast(scene, state, scene.metadata['dt'], **external_inputs(states, slice(index, index + 1)))
        assert bool(bd['accepted'].all() & ad['accepted'].all())
        assert all(torch.equal(getattr(before, key), getattr(after, key)) for key in ('x', 'q', 'v', 'omega'))
        assert all(torch.equal(value, after.history[key]) for key, value in (before.history or {}).items())
        inherited.append({'demo': demo, 'state_and_history_bitexact': True})
    assert len(inherited) == 10
    result = {'status': 'PASS', 'device': args.device, 'component_batch': args.component_batch, 'parent_checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'results': results, 'two_step_training_probes': training_probes, 'repeated_owner_probe': {'diagonal_omitted_cross_term_max_error': diagonal_error, 'coarse_operator_relative_error_with_guard': repeated_error, 'unsafe_singleton_uses_sparse_embedding': not args.component_batch, 'component_gram_includes_repeated_owner_cross_terms': args.component_batch}, 'additional_component_probes': additional, 'inherited_legacy': inherited, 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0, 'implementation_sha256_at_start': source, 'verification_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'scope': 'Same weights, rigid component operators, attention, state/history and head gradients. Mimic projection and fixed physical budget remain. Operator timing excludes fresh collision queries and rendering; full native task quality and realtime remain separate.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
