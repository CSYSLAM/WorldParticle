"""Round-trip a frozen original response's targets through the new decoder."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--residual-checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--body-retarget', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--check-dynamics', action='store_true')
    p.add_argument('--dynamics-free-only', action='store_true')
    a = p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs, predict
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.material_coefficient_targets import inverse_targets
    from wp_vbd.temporal_dynamics import PREFIX
    torch.set_num_threads(1)
    original = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    saved = torch.load(a.residual_checkpoint, map_location='cpu', weights_only=True)
    parent = MixedSolver(original['model_config']).eval()
    parent.load_state_dict(original['model']); parent.requires_grad_(False)
    rows = []
    for hops in [-1, 2]:
        config = {**saved['model_config'], 'direct_surface_residual_contact_hops':hops}
        model = MixedSolver(config).eval()
        model.load_state_dict(saved['model']); model.requires_grad_(False)
        for key, value in original['model'].items():
            assert torch.equal(value, model.state_dict()[key]), key
        for path, index in [('outputs/cloth_v46/own_panel_training_native_pairs.pt', 0),
                            ('outputs/cloth_v46/cold_sources/grasp_02.pt', 4),
                            ('outputs/cloth_v46/cold_sources/grasp_02.pt', 0)]:
            sample = torch.load(ROOT/path, map_location='cpu', weights_only=True, mmap=True)['samples'][index]
            batch = pack_graphs([sample['frame']], 'cpu')
            contact, _, _ = restore(batch.scene, sample['contact_packet'])
            kw = dict(latent=sample['spatial_latent'], history=sample['history'], readout_contact=contact)
            with torch.no_grad():
                batch.parent_prediction, _, _ = predict(parent, batch, **kw)
                target = inverse_targets(parent, batch, contact, history=sample['history'], residual_contact_hops=hops, retarget_body=a.body_retarget)
                if not a.body_retarget:
                    assert torch.equal(target['target_position'], batch.target.x[:, target['ids']])
                    assert torch.equal(target['target_velocity'], batch.target.v[:, target['ids']])
                valid = target['valid']; count = int(valid.sum())
                valid_history = sample['history'].get(PREFIX+'valid')
                past = int(valid_history.sum()) if valid_history is not None else 0
                if not past:
                    assert count == 0
                    rows.append(dict(hops=hops, history=past, valid_nodes=0, zero_gate_respected=True))
                    continue
                assert count > 0
                def inject(module, args, output):
                    return torch.cat((output[..., :16], torch.where(valid[..., None], target['logits'], torch.zeros_like(target['logits']))), -1)
                hook = model.direct_response.surface_direction_head.register_forward_hook(inject)
                try:
                    prediction, _, _ = predict(model, batch, **kw)
                finally:
                    hook.remove()
                ids = target['ids']
                x = float((prediction.x[:, ids]-target['target_position'])[valid].abs().max())
                v = float((prediction.v[:, ids]-target['target_velocity'])[valid].abs().max())
                assert x < 1e-7 and v < 1e-5, (hops, past, x, v)
                rows.append(dict(hops=hops, history=past, valid_nodes=count,
                                 maximum_position_error_m=x, maximum_velocity_error_m_s=v,
                                 attenuated_fringe_nodes=target['report']['attenuated_fringe_nodes']))
    dynamics_report = None
    if a.check_dynamics:
        from wp_vbd.contact_correction_cache import supervised_loss
        from wp_vbd.direct_objective import DirectObjective
        sample = torch.load(ROOT/'outputs/cloth_v46/own_panel_training_native_pairs.pt', map_location='cpu', weights_only=True, mmap=True)['samples'][0]
        batch = pack_graphs([sample['frame']], 'cpu')
        objective = DirectObjective(batch.scene)
        contact, _, _ = restore(batch.scene, sample['contact_packet'])
        from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
        ids = torch.where((batch.scene.kind == 1)&batch.scene.movable)[0]
        protected = SurfaceDynamicsDecoder.contact_neighborhood(batch.scene, batch.seed, contact, ids, 2)
        excluded = torch.zeros(batch.scene.n, dtype=torch.bool)
        excluded[ids] = protected.any(0)
        with torch.no_grad():
            reference_loss, _ = objective.surface_dynamics(batch.target, batch.target, batch.start,
                                                         sample['frame']['dt'], relative_membrane_rate=True)
            poisoned = batch.target.clone()
            poisoned.x[:, excluded] += .002
            poisoned.v[:, excluded] += .2
            masked_loss, _ = objective.surface_dynamics(poisoned, batch.target, batch.start,
                sample['frame']['dt'], relative_membrane_rate=True, excluded_nodes=excluded)
            unmasked_loss, _ = objective.surface_dynamics(poisoned, batch.target, batch.start,
                sample['frame']['dt'], relative_membrane_rate=True)
        assert float(reference_loss) < 1e-10
        assert float(masked_loss) < 1e-10 and float(unmasked_loss) > 1e-5
        if a.dynamics_free_only:
            model.config['direct_surface_dynamics_free_only'] = True
        for part in ('endpoint_delta', 'residual_defect'):
            getattr(model.direct_response.surface_direction_head, part).requires_grad_(True)
        _, terms, _ = supervised_loss(model, sample, 'cpu', current_encoding=True)
        keys = ('surface_metric_rate', 'surface_worst_metric', 'surface_hinge_rate', 'surface_hinge_quadrature')
        loss = torch.stack([terms[k] for k in keys]).mean()
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        norm = sum(float(g.square().sum()) for g in gradients)**.5
        assert norm > 0 and all(bool(torch.isfinite(g).all()) for g in gradients)
        dynamics_report = dict(native_reference_loss=float(reference_loss),
                               excluded_node_intervention_masked_loss=float(masked_loss),
                               excluded_node_intervention_unmasked_loss=float(unmasked_loss),
                               free_only=a.dynamics_free_only,
                               student_loss=float(loss.detach()), residual_gradient_norm=norm,
                               terms={k:float(terms[k].detach()) for k in keys})
    if 'newton' in sys.modules:
        raise AssertionError('No native dynamics in decoder algebra checks')
    report = dict(status='PASS', round_trips=rows, native_calls=0, native_body_retarget=a.body_retarget,
                  native_dynamics_supervision=dynamics_report,
                  scope='Frozen original vs actual new decoder, full/partial/empty history and contact fringe. Not an autonomous quality test.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
