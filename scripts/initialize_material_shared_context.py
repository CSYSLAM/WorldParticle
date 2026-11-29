"""Migrate a zero-output material adapter to the full shared latent.

The new projection reuses the existing encoder output. Verify unchanged
physical readouts, live training gradients and pure-cloth isolation before
exporting an explicitly untrained, unqualified initialization.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'manifest', 'export', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    sys.modules['newton'] = sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import pack_graphs, predict, cpu
    from train_surface_consolidation import Files, digest
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1)
    torch.manual_seed(20261128)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    old = MixedSolver(saved['model_config']).eval().requires_grad_(False)
    old.load_state_dict(saved['model'], strict=True)
    adapter = old.direct_response.surface_additive.coupled_free_adapter
    if adapter is None or adapter.global_context is not None:
        raise ValueError('An existing adapter without shared-context projection is required')
    if any(bool(v.ne(0).any()) for v in adapter.output.parameters()):
        raise ValueError('Exact migration requires the explicitly zero-output adapter')
    config = dict(saved['model_config'], direct_surface_additive_coupled_global_context=True)
    new = MixedSolver(config).eval().requires_grad_(False)
    missing, unexpected = new.load_state_dict(saved['model'], strict=False)
    prefix = 'direct_response.surface_additive.coupled_free_adapter.global_context.'
    if unexpected or not missing or any(not key.startswith(prefix) for key in missing):
        raise ValueError('Unexpected migration state keys')
    initial = {k:v.clone() for k,v in new.state_dict().items()}
    def forbid(*args, **kwargs):
        raise AssertionError('Encoder forbidden in cached migration checks')
    old.protected_response.hierarchy.forward = forbid
    new.protected_response.hierarchy.forward = forbid
    manifest = json.loads(a.manifest.read_text())
    files = Files()
    def fetch(source, index=None):
        data = files.get(source['path'], source['sha256'])
        encoded = files.get(source['encoded_path'], source['encoded_sha256'])
        records = [r for r in encoded['records'] if r['split'] == 'training']
        if not records:
            raise ValueError('Training-only migration queries required')
        record = records[len(records)//2] if index is None else next(
            r for r in records if r['locator']['sample_index'] == index)
        return data, record
    checks = []
    with torch.no_grad():
        for group in ('grasp', 'bag'):
            source = next(s for s in manifest['sources'] if s['group'] == group)
            data, record = fetch(source)
            sample = data['samples'][record['locator']['sample_index']]
            results = [supervised_loss(m, sample, 'cpu', final_latent=record['final_latent'],
                                       return_fields=True) for m in (old, new)]
            assert torch.equal(results[0][2]['filtered_fields'], results[1][2]['filtered_fields'])
            assert torch.equal(results[0][0], results[1][0])
            checks.append(dict(group=group, filtered_fields_bit_identical=True,
                               supervised_loss_bit_identical=True))
        source = next(s for s in manifest['sources'] if s['group'] == 'twist')
        data, record = fetch(source)
        twist_frame = data['frames'][record['locator']['frame_index']]
        twist_latent = record['final_latent']
        twist_before = predict(old, pack_graphs([twist_frame], 'cpu'), final_latent=twist_latent)[0]
    source = next(s for s in manifest['sources'] if s['source_id'] == 'held01_native')
    data, record = fetch(source, 80)
    sample = data['samples'][80]
    adapter = new.direct_response.surface_additive.coupled_free_adapter
    adapter.requires_grad_(True)
    loss, _, _ = supervised_loss(new, sample, 'cpu', final_latent=record['final_latent'])
    loss.backward()
    output_norm = sum(float(v.grad.square().sum()) for v in adapter.output.parameters()
                      if v.grad is not None)**.5
    assert output_norm > 0
    # The feature gradient is zero at a zero output layer. A small in-memory
    # output perturbation checks that learning can subsequently reach it.
    with torch.no_grad():
        adapter.output.weight.add_(1e-4*torch.randn_like(adapter.output.weight))
    new.zero_grad(set_to_none=True)
    loss, _, _ = supervised_loss(new, sample, 'cpu', final_latent=record['final_latent'])
    loss.backward()
    gradients = [v.grad for v in adapter.global_context.parameters() if v.grad is not None]
    assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
    context_norm = sum(float(g.square().sum()) for g in gradients)**.5
    assert context_norm > 0
    with torch.no_grad():
        twist_after = predict(new, pack_graphs([twist_frame], 'cpu'), final_latent=twist_latent)[0]
    assert all(torch.equal(getattr(twist_before, key), getattr(twist_after, key))
               for key in ('x', 'q', 'v', 'omega'))
    new.load_state_dict(initial, strict=True)
    assert all(torch.equal(v, new.state_dict()[key]) for key,v in saved['model'].items())
    assert all(torch.equal(v, new.state_dict()[key]) for key,v in initial.items())
    if a.export.exists():
        raise FileExistsError(a.export)
    a.export.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(dict(model=cpu(new.state_dict()), model_config=config, step=0, qualified=False,
        stage='ZERO_COMPATIBLE_SHARED_MATERIAL_CONTEXT', parent_checkpoint=str(a.checkpoint.resolve()),
        parent_sha256=digest(a.checkpoint), optimizer_updates=0), a.export)
    result = dict(status='PASS_ZERO_SHARED_CONTEXT_MIGRATION', checks=checks,
        all_parent_parameters_bit_identical=True, perturbation_restored_bit_identical=True,
        pure_twist_state_bit_identical_after_adapter_perturbation=True,
        added_parameters=sum(v.numel() for v in adapter.global_context.parameters()),
        total_adapter_parameters=sum(v.numel() for v in adapter.parameters()),
        zero_output_gradient_norm=output_norm, perturbed_shared_context_gradient_norm=context_norm,
        encoder_calls=0, native_calls=0, optimizer_updates=0, qualified=False,
        checkpoint=str(a.export.resolve()), checkpoint_sha256=digest(a.export), scope=__doc__)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
