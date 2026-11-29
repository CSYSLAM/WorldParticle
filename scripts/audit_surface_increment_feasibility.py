"""Audit free-vertex displacement/endpoint-velocity output constraints.

Assume an ideal native velocity correction and unrestricted direction
coefficients. Infeasibility even under that relaxation proves a limitation
of the current position/velocity contract for the sampled input. A passing
test is not sufficient to certify realizability or autonomous quality.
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
    parser.add_argument('--source', required=True)
    parser.add_argument('--times', type=float, nargs='+', default=[.55, 1.3, 2.2, 3.2])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.modules['newton'] = None
    sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs
    from wp_vbd.contact_correction_cache import supervised_loss, restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from wp_vbd import surface_motion_readout
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(saved['model_config']).eval()
    model.load_state_dict(saved['model'], strict=True)
    model.requires_grad_(False)
    files = Files()
    source = next(s for s in json.loads(args.manifest.read_text())['sources']
                  if s['source_id'] == args.source)
    if source['mode'] != 'contact':
        raise ValueError('An independently labeled native contact shard is required')
    data = files.get(source['path'], source['sha256'])
    encoded = files.get(source['encoded_path'], source['encoded_sha256'])
    branch = model.direct_response.surface_additive
    if branch is None or branch.chart_gate is None:
        raise ValueError('This audit requires the declared additive position/velocity chart')
    captured = {}

    def before(module, positional, keywords):
        captured.update(ids=positional[7], dt=positional[3],
            limit=module.budget_factor*positional[8][:, positional[7]],
            position=keywords['base_position'].detach().clone(),
            velocity=keywords['base_velocity'].detach().clone(),
            seed_velocity=keywords['seed_velocity'].detach().clone())

    hook = branch.register_forward_pre_hook(before, with_kwargs=True)
    def after(module, positional, result):
        captured['material_position'] = result[0].detach().clone()
        captured['material_velocity'] = result[1].detach().clone()
    output_hook = branch.register_forward_hook(after)
    original = surface_motion_readout.coupled_increment

    def chart(*positional, **keywords):
        value = original(*positional, **keywords)
        captured['chart'] = (value-positional[2]).detach().clone()
        return value

    surface_motion_readout.coupled_increment = chart
    rows = []
    try:
        for time in args.times:
            record = min(encoded['records'], key=lambda r: abs(
                data['samples'][r['locator']['sample_index']]['frame']['provenance']['time_start']-time))
            sample = data['samples'][record['locator']['sample_index']]
            batch = pack_graphs([sample['frame']], 'cpu')
            with torch.no_grad():
                supervised_loss(model, sample, final_latent=record['final_latent'])
            a = captured
            ids = a['ids']
            contact, _, _ = restore(batch.scene, sample['contact_packet'])
            _, outer = SurfaceDynamicsDecoder.contact_neighborhood(
                batch.scene, batch.seed, contact, ids, 2, outer_ring=True)
            free = ~outer
            if not free.any():
                raise ValueError('A nonempty free region is required')
            c = a['chart'][:, ids, :3]
            norm2 = c.square().sum(-1)
            current = ((branch.last_chart_correction[:, ids, :3]*c).sum(-1)/norm2.clamp_min(1e-30)).clamp(0, 1)
            desired_v = (batch.target.v-a['seed_velocity'][..., :3])[:, ids]-a['velocity'][:, ids, :3]
            displacement = ((batch.target.x-batch.seed.x)[:, ids]-a['position'][:, ids, :3]
                            -.5*a['dt']*desired_v)
            ideal = (c*displacement).sum(-1)/norm2.clamp_min(1e-30)
            modes = {}
            baseline_defect = ((a['material_position'][:, ids, :3]
                                -.5*a['dt']*a['material_velocity'][:, ids, :3])/(.25*a['dt']))
            for name, lo, hi in (
                ('current_chart', current, current),
                ('quarter_adjustment', (current-.25).clamp(0, 1), (current+.25).clamp(0, 1)),
                ('full_chart', torch.zeros_like(current), torch.ones_like(current))):
                activation = ideal.clamp(lo, hi)
                required = ((displacement-c*activation[..., None]).norm(dim=-1)
                            /(a['dt']*a['limit'][..., 0]).clamp_min(1e-30))
                modes[name] = dict(required_defect_factor_p99=float(torch.quantile(required[free], .99)),
                    infeasible_fraction={str(factor): float((required[free] > factor).double().mean())
                                         for factor in (.25, .5, .75, 1.)})
                residual = displacement-c*activation[..., None]
                residual_budget = {}
                for factor in (.25, .5, .75, 1.):
                    # Actual zero-compatible coupling extension:
                    # defect = .25*h*b0 + factor*h*(b_new-b0).
                    needed = residual/(factor*a['dt'])+(1-.25/factor)*baseline_defect
                    usage = needed.norm(dim=-1)/a['limit'][..., 0].clamp_min(1e-30)
                    residual_budget[str(factor)] = dict(
                        infeasible_fraction=float((usage[free] > 1).double().mean()),
                        bound_usage_p99=float(torch.quantile(usage[free], .99)))
                modes[name]['zero_compatible_coupling_extension'] = residual_budget
            rows.append(dict(time=sample['frame']['provenance']['time_start'], free_nodes=int(free.sum()),
                current_chart_median=float(current[free].median()),
                velocity_target_outside_sphere_fraction=float(
                    (desired_v.norm(dim=-1)[free] >= a['limit'][..., 0][free]).double().mean()),
                modes=modes))
    finally:
        hook.remove()
        output_hook.remove()
        surface_motion_readout.coupled_increment = original
    report = dict(source=args.source, source_split=source['split'], rows=rows,
        native_calls=0, optimizer_updates=0,
        scope='Same-input free-node contract audit with ideal native velocity; directions, coefficient bounds, and contact filtering can further restrict it. Passing is not a quality certificate.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
