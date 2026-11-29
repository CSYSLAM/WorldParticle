"""Exercise the nonzero coarse-step residual on an actual contact query.

Local contract verification only; this does not certify autonomous physics.
All parameter perturbations are in memory and no teacher solver is used.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'manifest', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--source', default='own_held03_native')
    parser.add_argument('--time', type=float, default=.55)
    args = parser.parse_args()
    sys.modules['newton'] = None
    sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs, predict
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from train_surface_consolidation import Files

    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(saved['model_config']).eval()
    model.load_state_dict(saved['model'], strict=True)
    model.requires_grad_(False)
    branch = model.direct_response.surface_additive
    head = branch.coupled_free_output
    if head is None:
        raise ValueError('The conditional free-material readout is required')
    files = Files()
    source = next(s for s in json.loads(args.manifest.read_text())['sources']
                  if s['source_id'] == args.source)
    data = files.get(source['path'], source['sha256'])
    encoded = files.get(source['encoded_path'], source['encoded_sha256'])
    record = min(encoded['records'], key=lambda r: abs(
        data['samples'][r['locator']['sample_index']]['frame']['provenance']['time_start']-args.time))
    sample = data['samples'][record['locator']['sample_index']]
    batch = pack_graphs([sample['frame']], 'cpu')
    contact, _, _ = restore(batch.scene, sample['contact_packet'])
    surface = (batch.scene.kind == 1) & batch.scene.movable
    ids = torch.where(surface)[0]
    protected, outer = SurfaceDynamicsDecoder.contact_neighborhood(
        batch.scene, batch.seed, contact, ids, 2, outer_ring=True)
    assert protected.any() and (~outer).any(), 'Both free and protected nodes must be present'

    def forbid(*args, **kwargs):
        raise AssertionError('This cached test must not run the encoder')

    model.protected_response.hierarchy.forward = forbid
    captured = {}

    def capture(module, inputs, output):
        captured['position'], captured['velocity'] = output

    hook = branch.register_forward_hook(capture)
    rows = []
    try:
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            # Nonzero, deterministic coefficients for both material fields;
            # keep the integration-chart coefficient at zero to isolate it.
            head.bias[:20].copy_(torch.linspace(-.15, .15, 20))
            for factor in (.25, .5, .75):
                branch.coupled_defect_factor = factor
                _, position, velocity = predict(model, batch, readout_contact=contact,
                                               final_latent=record['final_latent'])
                rows.append(dict(raw_position=captured['position'].clone(),
                    raw_velocity=captured['velocity'].clone(),
                    position=position.clone(), velocity=velocity.clone(),
                    chart=branch.last_chart_correction.clone()))
            baseline = rows[0]
            for row in rows[1:]:
                assert torch.equal(row['raw_velocity'], baseline['raw_velocity'])
                assert torch.equal(row['velocity'], baseline['velocity'])
                assert torch.equal(row['chart'], baseline['chart'])
                assert torch.equal(row['raw_position'][:, ids][protected],
                                   baseline['raw_position'][:, ids][protected])
                assert torch.equal(row['position'][:, ids][protected],
                                   baseline['position'][:, ids][protected])
                assert torch.equal(row['raw_position'][:, ~surface],
                                   baseline['raw_position'][:, ~surface])
                assert torch.isfinite(row['position']).all()
            delta = rows[2]['raw_position']-baseline['raw_position']
            assert delta.abs().max() > 0, 'No added position authority'
            assert torch.allclose(delta, 2*(rows[1]['raw_position']-baseline['raw_position']),
                                  rtol=1e-6, atol=1e-12), 'Residual expansion must be linear in its factor'
        head.requires_grad_(True)
        _, position, velocity = predict(model, batch, readout_contact=contact,
                                       final_latent=record['final_latent'])
        captured['position'].square().sum().backward()
        gradients = [p.grad for p in head.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        gradient_norm = sum(float(g.norm()) for g in gradients)
        assert gradient_norm > 0
        assert all(p.grad is None for n, p in model.named_parameters()
                   if not n.startswith('direct_response.surface_additive.coupled_free_output.'))
    finally:
        hook.remove()
    report = dict(status='PASS', source=args.source,
        time=sample['frame']['provenance']['time_start'],
        velocity_bit_identical=True, protected_position_bit_identical=True,
        chart_bit_identical=True, other_types_raw_position_bit_identical=True,
        linear_factor_expansion=True, maximum_extra_displacement_m=float(delta.abs().max()),
        gradient_norm=gradient_norm, encoder_calls=0, native_solver_calls=0,
        scope='Nonzero local output contract only; no autonomous task qualification')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
