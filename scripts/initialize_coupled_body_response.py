"""Add a zero-output coupled robot reaction head and verify migration.

This introduces a learned readout, no encoder or physics iterations. Native
targets are used only to check that the new body readout has a live gradient.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','export','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--material-contact',action='store_true',
                   help='Ensure a local material-contact readout exists; retain trained parent weights when already present')
    a=p.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import pack_graphs,predict,cpu
    from train_surface_consolidation import Files,digest
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261127)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    old=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    old.load_state_dict(saved['model'],strict=True)
    if old.direct_response.surface_additive.body_contact is not None:
        raise ValueError('The parent must not already contain a coupled robot reaction head')
    new_local_contact=a.material_contact and old.direct_response.surface_additive.contact_material_output is None
    config=dict(saved['model_config'],direct_surface_additive_body_contact=True)
    if a.material_contact:config['direct_surface_additive_contact_material']=True
    new=MixedSolver(config).eval().requires_grad_(False)
    missing,unexpected=new.load_state_dict(saved['model'],strict=False)
    prefixes=('direct_response.surface_additive.body_contact.',)
    if a.material_contact:prefixes+=('direct_response.surface_additive.contact_material_output.',)
    if unexpected or not missing or any(not k.startswith(prefixes) for k in missing):
        raise ValueError('Unexpected migration keys')
    def forbid(*args,**kwargs):raise AssertionError('No encoder in cached migration checks')
    old.protected_response.hierarchy.forward=forbid;new.protected_response.hierarchy.forward=forbid
    files=Files();manifest=json.loads(a.manifest.read_text());checks=[]
    with torch.no_grad():
        for group in ('grasp','bag'):
            source=next(s for s in manifest['sources'] if s['group']==group)
            data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
            records=[r for r in encoded['records'] if r['split']=='training']
            for index in sorted({0,len(records)//4,len(records)//2,len(records)-1}):
                record=records[index];sample=data['samples'][record['locator']['sample_index']]
                results=[supervised_loss(m,sample,'cpu',final_latent=record['final_latent'],return_fields=True) for m in (old,new)]
                assert torch.equal(results[0][2]['filtered_fields'],results[1][2]['filtered_fields'])
                assert torch.equal(results[0][0],results[1][0])
                checks.append(dict(group=group,index=index,all_filtered_fields_bit_identical=True))
        source=next(s for s in manifest['sources'] if s['group']=='twist')
        data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        record=next(r for r in encoded['records'] if r['split']=='training')
        frame=data['frames'][record['locator']['frame_index']]
        results=[predict(m,pack_graphs([frame],'cpu'),final_latent=record['final_latent']) for m in (old,new)]
        assert all(torch.equal(getattr(results[0][0],key),getattr(results[1][0],key)) for key in ('x','q','v','omega'))
    source=next(s for s in manifest['sources'] if s['group']=='grasp' and s.get('split')=='training')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    records=[r for r in encoded['records'] if r['split']=='training']
    record=min(records,key=lambda r:abs(data['samples'][r['locator']['sample_index']]['frame']['provenance']['time_start']-1.))
    sample=data['samples'][record['locator']['sample_index']];head=new.direct_response.surface_additive.body_contact
    head.requires_grad_(True)
    local_contact=new.direct_response.surface_additive.contact_material_output
    if a.material_contact:local_contact.requires_grad_(True)
    loss,_,_=supervised_loss(new,sample,'cpu',final_latent=record['final_latent'])
    loss.backward()
    gradients=[p.grad for p in head.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    norm=sum(float(g.square().sum()) for g in gradients)**.5
    assert norm>0
    local_norm=None
    if a.material_contact:
        local_gradients=[p.grad for p in local_contact.parameters() if p.grad is not None]
        assert local_gradients and all(torch.isfinite(g).all() for g in local_gradients)
        local_norm=sum(float(g.square().sum()) for g in local_gradients)**.5
        assert local_norm>0
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in saved['model'].items())
    a.export.parent.mkdir(parents=True,exist_ok=True)
    if a.export.exists():raise FileExistsError(a.export)
    atomic_save(dict(model=cpu(new.state_dict()),model_config=config,step=0,qualified=False,
        stage='ZERO_COMPATIBLE_COUPLED_BODY_RESPONSE',parent_checkpoint=str(a.checkpoint.resolve()),
        parent_sha256=digest(a.checkpoint),optimizer_updates=0),a.export)
    result=dict(status='PASS_ZERO_BODY_MIGRATION',checks=checks,twist_state_bit_identical=True,
        all_parent_parameters_bit_identical=True,added_body_parameters=sum(p.numel() for p in head.parameters()),
        added_contact_material_parameters=sum(p.numel() for p in local_contact.parameters()) if new_local_contact else 0,
        local_contact_migration='new_zero_output' if new_local_contact else 'preserved_parent',
        body_native_gradient_norm=norm,local_contact_native_gradient_norm=local_norm,
        encoder_calls=0,native_calls=0,optimizer_updates=0,
        checkpoint=str(a.export.resolve()),checkpoint_sha256=digest(a.export),qualified=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
