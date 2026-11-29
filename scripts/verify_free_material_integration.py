"""Check learned free integration bounds on an actual cached physical query.

This is a same-input contract, not an autonomous grasp certificate. The
scalar head is zeroed locally, then perturbed in both directions; no saved
weights, physical states, encoder weights or cache files are changed.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', default='grasp_06')
    parser.add_argument('--time', type=float, default=.1)
    args = parser.parse_args()
    sys.modules['newton'] = None
    sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs, predict
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from wp_vbd import surface_motion_readout
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(saved['model_config']).eval()
    model.load_state_dict(saved['model'], strict=True)
    model.requires_grad_(False)
    head = model.direct_response.surface_additive.free_chart_output
    if head is None:
        raise ValueError('A learned free integration head is required')
    head.weight.zero_()
    head.bias.zero_()

    def forbid(*args, **kwargs):
        raise AssertionError('Cached integration verification must not run the encoder')

    model.protected_response.hierarchy.forward = forbid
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
    distance = model.direct_response.surface_additive.free_candidate_distance
    protected, outer = SurfaceDynamicsDecoder.contact_neighborhood(
        batch.scene, batch.seed, contact, ids, 2, outer_ring=True,
        minimum_depth=-distance if distance else 1e-7)
    gain = (~outer).to(batch.seed.x)+.5*(outer & ~protected).to(batch.seed.x)
    assert protected.any() and (~outer).any(), 'Query must exercise protected and free regions'
    original = surface_motion_readout.coupled_increment
    defects = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        defects.append(result-args[2])
        return result

    surface_motion_readout.coupled_increment = capture
    try:
        with torch.no_grad():
            def proposal():
                return predict(model, batch, readout_contact=contact,
                               final_latent=record['final_latent'])
            _, position0, velocity0 = proposal()
            chart0 = model.direct_response.surface_additive.last_chart_correction.clone()
            for sign in (-1., 1.):
                head.bias.fill_(sign)
                _, position, velocity = proposal()
                change = model.direct_response.surface_additive.last_chart_correction-chart0
                assert torch.equal(position[:, ids][protected], position0[:, ids][protected])
                assert torch.equal(velocity, velocity0)
                assert torch.equal(position[:, ~surface], position0[:, ~surface])
                bound = .25*gain[..., None]*defects[-1][:, ids].abs()
                assert bool((change[:, ids].abs() <= bound+1e-15).all())
                assert change.abs().max() > 0
    finally:
        surface_motion_readout.coupled_increment = original
    report = dict(status='PASS', contact_neighborhood_raw_positions_bit_identical=True,
        raw_other_type_positions_bit_identical=True, all_endpoint_velocity_increments_bit_identical=True,
        both_adjustment_signs_bounded_by_quarter_defect=True, protected_nodes=int(protected.sum()),
        free_nodes=int((~outer).sum()), native_calls=0, encoder_calls=0,
        scope='Same-input nonzero-head contracts; does not certify autonomous contact stability')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
