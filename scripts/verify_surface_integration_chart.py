"""Check endpoint algebra, migration and gradients before autonomous rollout.

Uses training-only continuous VBD endpoints and actual cached grasp/bag
queries. This is an integration contract, never a task-quality certificate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'manifest', 'golden', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    sys.modules['newton'] = None
    sys.modules['warp'] = None
    import torch
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.surface_motion_readout import coupled_increment
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)

    def forbid(*a, **kw):
        raise AssertionError('Cached chart verification must not call the encoder')

    model.protected_response.hierarchy.forward = forbid
    branch = model.direct_response.surface_additive
    migration = []
    for row in torch.load(args.golden, map_location='cpu', weights_only=True):
        source = row['source']
        data = torch.load(source['path'], map_location='cpu', weights_only=True, mmap=True)
        encoded = torch.load(source['encoded_path'], map_location='cpu', weights_only=True, mmap=True)
        record = encoded['records'][row['record_index']]
        sample = data['samples'][record['locator']['sample_index']]
        branch.chart_mode = row['mode']
        branch.chart_version = 1
        with torch.no_grad():
            value, terms, audit = supervised_loss(model, sample, 'cpu',
                final_latent=record['final_latent'], return_fields=True, return_proposal=True)
        assert torch.equal(value, row['loss'])
        assert all(torch.equal(terms[key], row['terms'][key]) for key in terms)
        assert torch.equal(audit['filtered_fields'], row['filtered_fields'])
        assert all(torch.equal(getattr(audit['proposal'], key), old)
                   for key, old in row['proposal'].items())
        migration.append(dict(group=row['group'], mode=row['mode'], bit_identical=True))

    # Exercise the new expression on a real coupled query as well. A
    # synthetic algebra test alone could miss a blocked deployed readout.
    branch.chart_mode = 'bounded_defect'
    branch.chart_version = 3
    branch.chart_min_fraction = 0.
    branch.chart_gate.requires_grad_(True)
    value, _, _ = supervised_loss(model, sample, 'cpu', final_latent=record['final_latent'])
    value.backward()
    gradients = [p.grad for p in branch.chart_gate.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    real_gate_gradient_norm = sum(float(g.norm()) for g in gradients)
    assert real_gate_gradient_norm > 0, 'No live endpoint-chart gradient on the coupled query'
    assert all(p.grad is None for name, p in model.named_parameters()
               if not name.startswith('direct_response.surface_additive.chart_gate.'))

    manifest = json.loads(args.manifest.read_text())
    coverage = {1: [], 3: []}
    examples = 0
    with torch.no_grad():
        for source in manifest['sources']:
            if source['source_id'] not in {f'grasp_{i:02d}' for i in range(6)}:
                continue
            data = torch.load(source['path'], map_location='cpu', weights_only=True, mmap=True)
            encoded = torch.load(source['encoded_path'], map_location='cpu', weights_only=True, mmap=True)
            for record in encoded['records']:
                assert record['split'] == 'training'
                sample = data['samples'][record['locator']['sample_index']]
                frame = sample['frame']
                assert frame['provenance']['label_kind'] == 'PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT'
                scene = frame['scene']['values']
                ids = torch.where((scene['kind'] == 1) & scene['movable'])[0]
                h = frame['dt']
                start, seed, target = (frame[key] for key in ('start', 'seed', 'target'))
                v_seed = sample['contact_packet']['seed_velocity'][:, ids, :3]
                assert torch.allclose(v_seed, (seed['x'][:, ids]-start['x'][:, ids])/h,
                                      rtol=1e-6, atol=1e-10)
                dv = target['v'][:, ids]-v_seed
                dx = target['x'][:, ids]-seed['x'][:, ids]
                defect = target['x'][:, ids]-start['x'][:, ids]-h*target['v'][:, ids]
                assert torch.allclose(dx-h*dv, defect, rtol=1e-8, atol=1e-12)
                b1 = 1.5*h*((v_seed-start['v'][:, ids]).norm(dim=-1)+9.81*h)
                b3 = 1.5*h*((target['v'][:, ids]-start['v'][:, ids]).norm(dim=-1)
                             +dv.norm(dim=-1)+9.81*h)
                coverage[1].append((dx-.5*h*dv).norm(dim=-1)/b1.clamp_min(1e-30))
                coverage[3].append(defect.norm(dim=-1)/b3.clamp_min(1e-30))
                examples += 1
    assert examples == 168, 'All six training materials must be covered; held-out materials forbidden'

    contracts = []
    ids = torch.tensor([0])
    for gravity in (0., 9.81):
        magnitudes = []
        for h in (.01, .005):
            scene = SimpleNamespace(gravity=torch.tensor([0., 0., -gravity], dtype=torch.float64))
            start = SimpleNamespace(v=torch.zeros(1, 2, 3, dtype=torch.float64))
            seed = torch.zeros(1, 2, 6, dtype=torch.float64)
            seed[:, 0, 0] = 2*h
            dv = torch.zeros_like(seed)
            dv[:, 0, 1] = 3*h
            raw = torch.zeros_like(seed)
            raw[:, 0, 2] = 100*h*h
            raw[:, 1] = 13  # Another type must be bit-identical.
            raw.requires_grad_(True)
            a = torch.tensor(.3, dtype=torch.float64, requires_grad=True)
            chart = coupled_increment(scene, start, raw, dv, seed, h, ids,
                                      version=3, defect_budget_scale=a)
            assert torch.equal(chart[:, 1], raw[:, 1])
            budget = 1.5*h*((seed[:, ids, :3]+dv[:, ids, :3]-start.v[:, ids]).norm(dim=-1)
                            +dv[:, ids, :3].norm(dim=-1)+gravity*h)*a
            assert ((chart[:, ids, :3]-h*dv[:, ids, :3]).norm(dim=-1) <= budget+1e-14).all()
            gradients = torch.autograd.grad(chart[:, ids].sum(), (a, raw))
            assert all(torch.isfinite(g).all() for g in gradients) and gradients[0].abs() > 0
            magnitudes.append(float(chart[:, ids, :3].detach().norm()))
            for raw_value in (0., 1e6):
                r = torch.full_like(seed, raw_value, requires_grad=True)
                gate = torch.tensor(0., dtype=torch.float64, requires_grad=True)
                z = torch.zeros_like(seed)
                result = coupled_increment(scene, start, r, z, z, h, ids,
                                           version=3, defect_budget_scale=gate)
                assert torch.equal(result[:, ids, :3], z[:, ids, :3])
                grads = torch.autograd.grad(result[:, ids].sum(), (gate, r))
                assert all(torch.isfinite(g).all() for g in grads)
        assert abs(magnitudes[0]/magnitudes[1]-4) < 1e-10
        contracts.append(dict(gravity=gravity, half_dt_displacement_ratio=magnitudes[1]/magnitudes[0],
                              finite_gradients=True, zero_gate_can_disable_defect=True))
    report = dict(status='PASS_INTEGRATION_CONTRACT_PENDING_AUTONOMOUS_TASKS',
        checkpoint_sha256=hashlib.file_digest(args.checkpoint.open('rb'), 'sha256').hexdigest(),
        legacy_migration=migration, endpoint_training_examples=examples,
        held_out_materials_used=False, endpoint_identity=True,
        real_coupled_query_gate_gradient_norm=real_gate_gradient_norm,
        normalized_defects={str(v): dict(coverage=float((torch.cat(values).flatten() <= 1).double().mean()),
            p95=float(torch.quantile(torch.cat(values).flatten(), .95))) for v, values in coverage.items()},
        time_scaling_and_gradient_contracts=contracts,
        extra_parameters=0, encoder_calls=0, native_solver_calls=0, optimizer_updates=0,
        scope=__doc__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
