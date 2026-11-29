"""Verify zero migration and the new material kick/drift before training."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--balanced',action='store_true')
    p.add_argument('--contact-slip',action='store_true')
    p.add_argument('--contact-transport',action='store_true')
    a=p.parse_args()
    if a.contact_transport and not a.contact_slip:p.error('Contact transport requires contact-slip mode')
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import pack_graphs,loss as raw_loss
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    parent=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    config={**saved['model_config'],'direct_surface_additive_coupled_adapter_integrated':True}
    if a.balanced:config['direct_surface_additive_coupled_adapter_balanced']=True
    if a.contact_slip:config['direct_surface_additive_coupled_adapter_contact_slip']=True
    if a.contact_transport:config['direct_surface_additive_coupled_adapter_contact_transport']=True
    child=MixedSolver(config).eval().requires_grad_(False)
    for model in (parent,child):
        model.load_state_dict(saved['model'],strict=True)
        def forbid(*args,**kwargs):raise AssertionError('No encoder in cached adapter verification')
        model.protected_response.hierarchy.forward=forbid
    head=child.direct_response.surface_additive.coupled_free_adapter.output
    assert not bool(head.weight.any()) and not bool(head.bias.any()), 'Use the zero adapter initializer'
    manifest=json.loads(a.manifest.read_text());files=Files()
    source=next(s for s in manifest['sources'] if s['source_id']=='full_native_training')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    rows=[];nonzero=False
    for index in (0,180,540):
        record=encoded['records'][index];sample=data['samples'][record['locator']['sample_index']]
        z=record['final_latent']
        def evaluate(model):
            _,_,audit=supervised_loss(model,sample,'cpu',final_latent=z,return_proposal=True)
            return model.direct_response.last_surface_additive_fields.clone(),audit['proposal']
        with torch.no_grad():
            head.bias.zero_()
            before,state_before=evaluate(parent);zero,state_zero=evaluate(child)
            assert torch.equal(before,zero) and torch.equal(state_before.x,state_zero.x) and torch.equal(state_before.v,state_zero.v)
            unused=11 if a.contact_slip else 10
            head.bias[:10].copy_(torch.linspace(-.02,.02,10));head.bias[unused:].fill_(99.)
            active,_=evaluate(child)
            head.bias[unused:].zero_();ignored,_=evaluate(child)
            assert torch.equal(active,ignored), 'Independent position/chart rows must be inactive'
            difference=active-before
            error=float((difference[:,:,0,:3]-difference[:,:,1,:3]).abs().max())
            assert error<1e-13, 'New delta_x must equal h times new delta_v'
            if a.balanced:
                values=sample['frame']['scene']['values']
                ids=torch.where((values['kind']==1)&values['movable'])[0]
                mass=values['mass'][ids]
                dv=difference[:,ids,1,:3]/sample['frame']['dt']
                assert (dv*mass[None,:,None]).sum(1).abs().max()<1e-12
            nonzero|=bool(difference.abs().max()>1e-12)
            rows.append(dict(query=index,zero_output_bit_exact=True,new_position_velocity_error=error))
            if a.contact_slip:
                head.bias[10]=.4
                traction,_=evaluate(child)
                change=traction-active
                meta=child.direct_response.surface_additive.last_adapter_contact
                dv=change[:,meta['ids'],1,:3]/sample['frame']['dt']
                tangent=meta['tangent']
                assert ((dv*tangent).sum(-1)<=1e-12).all(), 'New traction must oppose current slip'
                assert (tangent+dv).norm(dim=-1).max()<=tangent.norm(dim=-1).max()+1e-12
                assert not bool(dv[tangent.norm(dim=-1)==0].any())
                if a.contact_transport:
                    motion=meta['motion_tangent']
                    dx_rate=change[:,meta['ids'],0,:3]/sample['frame']['dt']
                    assert ((dx_rate*motion).sum(-1)<=1e-12).all()
                    assert (motion+dx_rate).norm(dim=-1).max()<=motion.norm(dim=-1).max()+1e-12
                    assert not bool(dx_rate[motion.norm(dim=-1)==0].any())
                else:assert (change[:,:,0,:3]-change[:,:,1,:3]).abs().max()<1e-13
    assert nonzero
    head.bias.requires_grad_(True)
    fields,_=evaluate(child);fields.square().sum().backward()
    active_rows=11 if a.contact_slip else 10
    assert torch.isfinite(head.bias.grad).all() and head.bias.grad[:active_rows].norm()>0 and not bool(head.bias.grad[active_rows:].any())
    source=next(s for s in manifest['sources'] if s['group']=='twist' and s['mode']=='raw')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    record=encoded['records'][0];frame=data['frames'][record['locator']['frame_index']]
    # Changing contact rings is a deliberate coupled-material intervention;
    # prescribed sheets must retain the original support and output path.
    child.direct_response.surface_additive.coupled_material_contact_hops=0
    with torch.no_grad():
        _,first=raw_loss(parent,pack_graphs([frame]),final_latent=record['final_latent'])
        _,second=raw_loss(child,pack_graphs([frame]),final_latent=record['final_latent'])
        assert all(torch.equal(first[key],second[key]) for key in ('delta','velocity'))
    report=dict(status='PASS',queries=rows,balanced=a.balanced,contact_slip=a.contact_slip,pure_twist_path_bit_exact=True,
        pure_twist_zero_contact_ring_path_bit_exact=True,
        contact_interval_transport=a.contact_transport,
        new_velocity_gradient=float(head.bias.grad[:10].norm()),independent_new_position_channels_inactive=True,
        native_calls=0,encoder_calls=0,optimizer_updates=0,
        scope='New bulk uses h*delta_v; optional contact transport uses the same fraction on velocity and interval motion. Parent outputs preserved at zero')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
