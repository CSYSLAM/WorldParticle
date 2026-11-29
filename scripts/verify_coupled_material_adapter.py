"""Verify and export a zero-compatible nonlinear material adapter seed."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','manifest','export','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from train_surface_consolidation import Files,digest
    torch.set_num_threads(1);torch.manual_seed(20261126)
    saved=torch.load(a.base,map_location='cpu',weights_only=True)
    old=MixedSolver(saved['model_config']).eval().requires_grad_(False);old.load_state_dict(saved['model'],strict=True)
    cfg=dict(saved['model_config'],direct_surface_additive_coupled_free_adapter=True)
    new=MixedSolver(cfg).eval().requires_grad_(False)
    missing,unexpected=new.load_state_dict(saved['model'],strict=False)
    prefix='direct_response.surface_additive.coupled_free_adapter.'
    assert missing and not unexpected and all(k.startswith(prefix) for k in missing)
    adapter=new.direct_response.surface_additive.coupled_free_adapter
    initial={k:v.detach().clone() for k,v in adapter.state_dict().items()}
    def forbid(*args,**kwargs):raise AssertionError('Encoder forbidden in cached adapter verification')
    for model in (old,new):model.protected_response.hierarchy.forward=forbid
    files=Files();manifest=json.loads(a.manifest.read_text());checks=[];observed=[]
    hook=adapter.register_forward_pre_hook(lambda module,args:observed.append(tuple(x.detach().clone() for x in args)))
    for group in ('grasp','bag'):
        source=next(s for s in manifest['sources'] if s['group']==group)
        data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        records=[r for r in encoded['records'] if r['split']=='training'];record=records[len(records)//2]
        sample=data['samples'][record['locator']['sample_index']]
        with torch.no_grad():
            results=[supervised_loss(m,sample,'cpu',final_latent=record['final_latent'],return_fields=True) for m in (old,new)]
        assert torch.equal(results[0][0],results[1][0])
        assert torch.equal(results[0][2]['filtered_fields'],results[1][2]['filtered_fields'])
        checks.append(dict(group=group,zero_output_bit_identical=True))
    hook.remove();assert observed
    adapter.requires_grad_(True)
    loss,_,_=supervised_loss(new,sample,'cpu',final_latent=record['final_latent'])
    loss.backward()
    output_norm=sum(float(p.grad.norm()) for p in adapter.output.parameters() if p.grad is not None)
    assert output_norm>0
    new.zero_grad(set_to_none=True)
    with torch.no_grad():adapter.output.weight.fill_(1e-4)
    loss,_,_=supervised_loss(new,sample,'cpu',final_latent=record['final_latent']);loss.backward()
    norms={name:sum(float(p.grad.norm()) for p in module.parameters() if p.grad is not None)
           for name,module in (('feature',adapter.feature),('physics',adapter.physics),('output',adapter.output))}
    assert all(v>0 for v in norms.values())
    assert all(torch.isfinite(p.grad).all() for p in adapter.parameters() if p.grad is not None)
    assert all(p.grad is None for n,p in new.named_parameters() if not n.startswith(prefix))
    with torch.no_grad():
        args=observed[0];shifted=(args[0],args[1]+.01,*args[2:])
        material_difference=float((adapter(*args)-adapter(*shifted)).abs().max())
        assert material_difference>0
        source=next(s for s in manifest['sources'] if s['group']=='twist')
        data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        record=next(r for r in encoded['records'] if r['split']=='training')
        frame=data['frames'][record['locator']['frame_index']]
        values=[predict(m,pack_graphs([frame],'cpu'),final_latent=record['final_latent']) for m in (old,new)]
        assert all(torch.equal(getattr(values[0][0],key),getattr(values[1][0],key)) for key in ('x','q','v','omega'))
        assert all(torch.equal(values[0][i],values[1][i]) for i in (1,2))
    adapter.load_state_dict(initial);new.requires_grad_(False)
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in saved['model'].items())
    a.export.parent.mkdir(parents=True,exist_ok=True)
    if a.export.exists():raise FileExistsError(a.export)
    torch.save(dict(model=new.state_dict(),model_config=cfg,step=saved.get('step'),qualified=False,
        parent_checkpoint=str(a.base),parent_sha256=digest(a.base),optimizer_updates=0,
        stage='ZERO_COMPATIBLE_COUPLED_MATERIAL_ADAPTER_NOT_TRAINED'),a.export)
    report=dict(status='PASS',checks=checks,added_parameters=sum(p.numel() for p in adapter.parameters()),
        output_gradient_at_zero=output_norm,nonzero_adapter_gradients=norms,
        explicit_material_dependency=material_difference,pure_twist_bit_identical_with_nonzero_adapter=True,
        all_parent_tensors_bit_identical=True,encoder_calls=0,native_calls=0,optimizer_updates=0,
        exported_checkpoint=str(a.export),checkpoint_sha256=digest(a.export),task_qualified=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
