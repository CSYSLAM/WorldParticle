"""Separate A1, learned contact increments and native targets on cached queries.

This is a same-input diagnostic, not an autonomous grasp certificate. It
uses the deployed contact map and forbids native solvers and the encoder.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--source', default='own_held03_native')
    p.add_argument('--times', nargs='+', type=float, default=[.37, .77, 1.3, 2.17, 3.29])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    sys.modules['newton'] = None
    sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs, predict, move_proposal
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.contact_response_trust import filter_fields_with_surface_residual
    from wp_vbd.actuated_response import actuated_nodes
    from wp_vbd.data import State
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    def forbid(*args, **kwargs):
        raise AssertionError('Frozen-query audit must not call the encoder')
    model.protected_response.hierarchy.forward = forbid
    files = Files()
    source = next(s for s in json.loads(a.manifest.read_text())['sources'] if s['source_id'] == a.source)
    data = files.get(source['path'], source['sha256'])
    encoded = files.get(source['encoded_path'], source['encoded_sha256'])
    results = []
    with torch.no_grad():
        for time in a.times:
            record = min(encoded['records'], key=lambda r: abs(
                data['samples'][r['locator']['sample_index']]['frame']['provenance']['time_start']-time))
            sample = data['samples'][record['locator']['sample_index']]
            frame = sample['frame']; dt = frame['dt']
            batch = pack_graphs([frame], 'cpu'); scene = batch.scene
            contact, inverse, seed_velocity = restore(scene, sample['contact_packet'])
            raw, delta, velocity = predict(model, batch, readout_contact=contact, final_latent=record['final_latent'])
            fields = torch.stack((delta, velocity*dt), -2)*scene.dof[None, :, None]
            response = model.direct_response
            filtered, _ = filter_fields_with_surface_residual(scene, batch.seed, batch.start, fields, dt,
                contact, inverse, surface_residual=response.last_surface_residual_fields,
                surface_contact_response=(response.surface_additive if response.surface_additive is not None and
                    response.surface_additive.last_contact_packet is not None else None),
                surface_residual_normal_authority=response.surface_residual_normal_authority,
                surface_residual_mode=response.surface_residual_contact_mode,
                surface_gap_tolerance=response.surface_gap_tolerance, preserve_relative=True,
                allow_seed_slip_correction=response.learned_slip_correction, seed_velocity=seed_velocity,
                complete_grasp_friction=response.complete_grasp_friction,
                allow_surface_slip_correction=response.surface_learned_slip_correction and response.learned_slip_correction,
                allow_surface_normal_correction=response.surface_normal_correction and response.learned_slip_correction)
            x, q = move_proposal(scene, batch.seed, filtered[..., 0, :], batch.motions[0])
            final_velocity = seed_velocity+filtered[..., 1, :]/dt
            final = State(x, q, final_velocity[..., :3], final_velocity[..., 3:])
            soft = scene.candidates.soft; row = contact['soft_rows']; ports = soft.ports
            normal = soft.normal[None]
            active = row['force_eligible'] & (row['raw_depth'] > 1e-7) & (row['normal_load'] > 0)
            active &= actuated_nodes(scene)[ports.ids[:, 0]][None]
            def summarize(value):
                picked = value[active]
                return dict(mean=float(picked.mean()), maximum=float(picked.max())) if picked.numel() else None
            item = dict(time=frame['provenance']['time_start'], rows=int(active.sum()),
                depth_m=summarize(row['raw_depth']), normal_force_N=summarize(row['normal_load']),
                remaining_friction_N=summarize((scene.candidates.soft_material.friction[None]*row['normal_load']
                                                - row['tangent_force'].norm(dim=-1)).clamp_min(0)))
            meta=response.surface_additive.last_adapter_contact if response.surface_additive is not None else None
            if meta is not None and meta.get('normal_impulse_budget_scale') is not None:
                item['normal_impulse_budget_scale']=float(meta['normal_impulse_budget_scale'].min())
            previous = soft.geometry(batch.start, scene.body_com, jacobian=False)[0]
            seed_points = soft.geometry(batch.seed, scene.body_com, jacobian=False)[0]
            seed_relative = seed_points[:, :, 1]-seed_points[:, :, 0]
            for name, state in [('A1', batch.seed), ('raw', raw), ('filtered', final), ('native', batch.target)]:
                points, jac, _ = soft.geometry(state, scene.body_com)
                displacement = points[:, :, 1]-points[:, :, 0]-previous[:, :, 1]+previous[:, :, 0]
                increment = points[:, :, 1]-points[:, :, 0]-seed_relative
                v = seed_velocity if name == 'A1' else torch.cat((state.v, state.omega), -1)
                relative_velocity = torch.einsum('brsci,brsi->brc', ports.relative_jacobian(jac), v[:, ports.ids])
                tangent = lambda value: value-(value*normal).sum(-1, keepdim=True)*normal
                item[name] = dict(tangent_displacement_m=summarize(tangent(displacement).norm(dim=-1)),
                    tangent_velocity_m_s=summarize(tangent(relative_velocity).norm(dim=-1)),
                    tangent_interval_transport_m_s=summarize(tangent(displacement).norm(dim=-1)/dt),
                    endpoint_transport_difference_m_s=summarize((tangent(displacement)/dt-tangent(relative_velocity)).norm(dim=-1)),
                    normal_interval_transport_m_s=summarize((displacement*normal).sum(-1)/dt),
                    positive_normal_opening_m_s=summarize(((displacement*normal).sum(-1)/dt).clamp_min(0)),
                    normal_velocity_m_s=summarize((relative_velocity*normal).sum(-1)),
                    normal_increment_m=summarize((increment*normal).sum(-1)),
                    tangent_increment_m=summarize(tangent(increment).norm(dim=-1)))
            results.append(item)
    report = dict(checkpoint=str(a.checkpoint), source=a.source, status='DIAGNOSTIC_COMPLETE',
        contact_map=model.direct_response.surface_residual_contact_mode, rows=results,
        encoder_calls=0, native_solver_calls=0, scope=__doc__)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
