"""Verify an offline Native-to-coefficient inverse on a real training query.

The oracle uses target labels ONLY in this offline diagnostic. It is never
an inference path, trained checkpoint, native solver or accepted trajectory.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def inverse_targets(context,target):
    import torch
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as Decoder
    scene,seed,start,h,features,latent,contact,output_ids,velocity_budget=context['args']
    kw=context['kwargs'];module=context['module']
    if module.free_consistent or module.free_output is not None:
        raise ValueError('The current gated base plus coupled free field is required')
    confidence=kw.get('causal_confidence')
    if confidence is not None and not bool((confidence==1).all()):
        raise ValueError('Inverse probes require fully observed causal histories')
    ids,_,_,_,_,outputs=Decoder.graph(scene,output_ids)
    flags=Decoder.contact_flags(scene,seed,contact)[:,ids].to(latent)
    _,_,normal=Decoder.normal_context(scene,seed,start,features,ids,flags,contact)
    unit=lambda v:v/(v.square().sum(-1,keepdim=True)+1e-10).sqrt()
    basis=torch.cat((unit(features.polar[:,output_ids]),unit(features.material_directions[:,output_ids]),normal[:,outputs]),-2)
    pinv=torch.linalg.pinv(basis.transpose(-1,-2),rtol=1e-8)
    limit=module.budget_factor*velocity_budget[:,output_ids]
    before_position,before_velocity=context['output']
    old_impulse=before_velocity[:,output_ids,:3]
    wanted_impulse=target.v[:,output_ids]-kw['seed_velocity'][:,output_ids,:3]-kw['base_velocity'][:,output_ids,:3]
    chart=context['chart']
    wanted_position=target.x[:,output_ids]-seed.x[:,output_ids]-kw['base_position'][:,output_ids,:3]
    if chart is not None:wanted_position=wanted_position-chart[:,output_ids,:3]
    protected,outer=Decoder.contact_neighborhood(scene,seed,contact,output_ids,2,outer_ring=True,minimum_depth=-.004)
    free=~outer
    base=context['material_logits'].tanh().to(seed.x)
    if context['gate'] is not None:
        base=torch.cat((base[...,:10]*context['gate'][...,:1],
                        base[...,10:]*context['gate'][...,1:]),-1)
    def radial(coefficients):
        vector=(coefficients[...,None]*basis).sum(-2)
        return limit*vector/(1+vector.norm(dim=-1,keepdim=True))
    base_defect=radial(base[...,10:])
    total_defect=radial(base[...,10:]+context['coupled_logits'].tanh().to(seed.x)[...,10:20])
    factor=module.coupled_defect_factor
    reconstructed=factor*total_defect-(factor-.25)*base_defect
    old_physical=before_position[:,output_ids,:3]/h-.5*old_impulse
    if bool(free.any()) and float((reconstructed-old_physical)[free].abs().max())>2e-6:
        raise AssertionError('The observed free material chart differs from its inverse decomposition')
    old_defect=total_defect
    wanted_defect=(wanted_position/h-.5*wanted_impulse+(factor-.25)*base_defect)/factor
    logits=context['coupled_logits'].to(seed.x)
    wanted=[];valid=torch.ones_like(old_impulse[...,0],dtype=torch.bool)
    for offset,old,needed in ((0,old_impulse,wanted_impulse),(10,old_defect,wanted_defect)):
        magnitude=needed.norm(dim=-1,keepdim=True)
        valid=valid&(magnitude[...,0]<.99*limit[...,0])
        def radial_inverse(field):
            return field/(limit-field.norm(dim=-1,keepdim=True)).clamp_min(1e-12)
        delta=(pinv@(radial_inverse(needed)-radial_inverse(old))[...,None])[...,0]
        coefficient=logits[...,offset:offset+10].tanh()+delta
        valid=valid&(coefficient.abs().amax(-1)<.98)
        wanted.append(torch.atanh(coefficient.clamp(-.98,.98))-logits[...,offset:offset+10])
    valid=valid&free
    desired=torch.cat((*wanted,torch.zeros_like(wanted[0][...,:1])),-1).to(context['phi'])
    return dict(ids=output_ids,features=context['phi'],logits=desired,valid=valid,free=free,
                protected=protected,target_impulse=wanted_impulse,target_defect=wanted_defect,
                basis=basis,limit=limit,base_coefficients=base,base_defect=base_defect,
                coupled_logits=logits,defect_factor=factor)


def install_observer(model):
    context={};module=model.direct_response.surface_additive
    def before(owner,args,kwargs):
        context.clear();context.update(module=owner,args=args,kwargs=kwargs)
    def after(owner,args,kwargs,output):
        context.update(output=output,chart=owner.last_chart_correction,gate=owner.last_gate)
    handles=[module.register_forward_pre_hook(before,with_kwargs=True),
             module.register_forward_hook(after,with_kwargs=True),
             module.coupled_free_output.register_forward_hook(
                 lambda owner,args,value:context.update(coupled_logits=value)),
             module.output.register_forward_hook(
                 lambda owner,args,value:context.update(material_logits=value)),
             module.coupled_free_adapter.output.register_forward_pre_hook(
                 lambda owner,args:context.update(phi=args[0]))]
    return context,handles


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',default='held01_native');p.add_argument('--sample-index',type=int,default=80)
    a=p.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from train_surface_consolidation import Files,digest
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    adapter=model.direct_response.surface_additive.coupled_free_adapter
    if adapter is None or any(bool(p.ne(0).any()) for p in adapter.output.parameters()):
        raise ValueError('Start from the explicitly zero-output adapter')
    def forbid(*args,**kwargs):raise AssertionError('Encoder forbidden during cached inverse checks')
    model.protected_response.hierarchy.forward=forbid
    files=Files();manifest=json.loads(a.manifest.read_text())
    source=next(s for s in manifest['sources'] if s['source_id']==a.source)
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    record=next(r for r in encoded['records'] if r['locator']['sample_index']==a.sample_index)
    if record['split']!='training':raise ValueError('Only training queries may construct inverse targets')
    sample=data['samples'][a.sample_index]
    context,handles=install_observer(model)
    try:
        with torch.no_grad():
            _,_,audit=supervised_loss(model,sample,'cpu',final_latent=record['final_latent'],return_proposal=True)
            targets=inverse_targets(context,audit['target'])
            valid=targets['valid'];ids=targets['ids']
            if not bool(valid.any()):raise ValueError('No representable free targets')
            reference=audit['target'];before=audit['proposal']
            oracle=torch.where(valid[...,None],targets['logits'],torch.zeros_like(targets['logits']))
            baseline={name:float((getattr(before,name)[:,ids]-getattr(reference,name)[:,ids])[valid].square().mean().sqrt()) for name in ('x','v')}
        for handle in handles:handle.remove()
        original_forward=adapter.output.forward
        try:
            adapter.output.forward=lambda value:oracle.to(value)
            with torch.no_grad():
                _,_,check=supervised_loss(model,sample,'cpu',final_latent=record['final_latent'],return_proposal=True)
                errors={name:float((getattr(check['proposal'],name)[:,ids]-getattr(reference,name)[:,ids])[valid].square().mean().sqrt()) for name in ('x','v')}
        finally:adapter.output.forward=original_forward
        unchanged=all(torch.equal(v.detach().cpu(),saved['model'][k]) for k,v in model.state_dict().items())
        assert unchanged
        passed=errors['x']<2e-6 and errors['v']<2e-4
        result=dict(status='PASS_OFFLINE_INVERSE' if passed else 'INVERSE_MAPPING_MISMATCH',
            checkpoint_sha256=digest(a.checkpoint),source=a.source,sample_index=a.sample_index,
            free_nodes=int(targets['free'].sum()),valid_inverse_nodes=int(valid.sum()),
            baseline_rmse=baseline,offline_oracle_rmse=errors,all_weights_unchanged=unchanged,
            encoder_calls=0,native_calls=0,optimizer_updates=0,qualified=False,scope=__doc__)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
        return 0 if passed else 1
    finally:
        for handle in handles:handle.remove()


if __name__=='__main__':raise SystemExit(main())
