"""Verify that material feature updates cannot change the contact function."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    models=[]
    for path in (a.parent,a.checkpoint):
        saved=torch.load(path,map_location='cpu',weights_only=True)
        model=MixedSolver(saved['model_config']).eval().requires_grad_(False);model.load_state_dict(saved['model'])
        def forbid(*args,**kwargs):raise AssertionError('Frozen encoding only')
        model.protected_response.hierarchy.forward=forbid;models.append(model)
    parent,child=models;branch=child.direct_response.surface_additive
    assert branch.coupled_contact_adapter is not None and branch.coupled_material_quadrature
    manifest=json.loads(a.manifest.read_text());source=next(s for s in manifest['sources'] if s['source_id']=='full_native_training')
    files=Files();data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    rows=[]
    with torch.no_grad():
        for index in (0,180,540):
            r=encoded['records'][index];sample=data['samples'][r['locator']['sample_index']];z=r['final_latent']
            first=supervised_loss(parent,sample,'cpu',final_latent=z,return_fields=True,return_proposal=True)[2]
            second=supervised_loss(child,sample,'cpu',final_latent=z,return_fields=True,return_proposal=True)[2]
            exact=torch.equal(first['filtered_fields'],second['filtered_fields'])
            maximum=float((first['filtered_fields']-second['filtered_fields']).abs().max())
            native_equal=all(torch.equal(getattr(first['proposal'],key).float(),getattr(second['proposal'],key).float())
                             for key in ('x','q','v','omega'))
            if branch.coupled_contact_normal:
                # A four-RHS solve may reorder FP64 arithmetic relative to
                # two RHS. Require a sub-Native-precision bound AND exactly
                # equal Native-precision fields/endpoints; retain the delta.
                assert maximum<=1e-13 and native_equal
                assert torch.equal(first['filtered_fields'].float(),second['filtered_fields'].float())
            else:assert exact, 'Migration must preserve actual deployed fields'
            assert torch.equal(parent.direct_response.surface_additive.last_adapter_contact['gain'],branch.last_adapter_contact['gain'])
            rows.append(dict(query=index,initial_deployed_fields_bit_exact=exact,
                             maximum_field_difference=maximum,native_precision_endpoints_bit_exact=native_equal,
                             contact_fraction_bit_exact=True))
        original_output=branch.coupled_free_adapter.output.weight.clone()
        original_bias=branch.coupled_free_adapter.physics.bias.clone()
        branch.coupled_free_adapter.output.weight[:10].fill_(.0001)
        before=supervised_loss(child,sample,'cpu',final_latent=z,return_fields=True)[2]['filtered_fields'].clone()
        gain=branch.last_adapter_contact['gain'].clone()
        branch.coupled_free_adapter.physics.bias.add_(.1)
        after=supervised_loss(child,sample,'cpu',final_latent=z,return_fields=True)[2]['filtered_fields']
        assert torch.equal(gain,branch.last_adapter_contact['gain']), 'Bulk feature update changed frozen contact conditioning'
        difference=float((after-before).abs().max());assert difference>1e-12
        branch.coupled_free_adapter.output.weight.copy_(original_output)
        branch.coupled_free_adapter.physics.bias.copy_(original_bias)
    physical=branch.coupled_free_adapter.physical_material
    physical_gradient=None
    if physical is not None:
        physical.weight.requires_grad_(True)
        loss=supervised_loss(child,sample,'cpu',final_latent=z)[0]
        gradient=torch.autograd.grad(loss,physical.weight)[0]
        assert bool(torch.isfinite(gradient).all()) and bool(gradient.abs().sum()>0)
        physical_gradient=float(gradient.norm())
        physical.weight.requires_grad_(False)
    report=dict(status='PASS',queries=rows,material_feature_update_changes_material=True,
        material_feature_update_contact_fraction_bit_exact=True,material_field_change=difference,
        one_shared_backbone=True,encoder_calls=0,native_calls=0,
        physical_material_input_gradient_norm=physical_gradient,
        scope='Contact conditioning fork only; shared encoding reused. Complete autonomous gates remain mandatory.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
