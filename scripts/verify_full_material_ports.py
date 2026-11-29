"""Check full material authority without pinning barycentric contact vertices."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict,loss as raw_loss
    from wp_vbd.contact_correction_cache import restore,supervised_loss
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    child=MixedSolver(saved['model_config']).eval().requires_grad_(False);child.load_state_dict(saved['model'])
    parent=MixedSolver({**saved['model_config'],'direct_surface_additive_coupled_adapter_full_material':False,
                       'direct_surface_additive_coupled_material_quadrature':False,
                       'direct_surface_additive_coupled_separate_contact_adapter':False}).eval().requires_grad_(False)
    parent.load_state_dict({key:value for key,value in saved['model'].items()
                           if not key.startswith('direct_response.surface_additive.coupled_contact_adapter.')})
    for model in (child,parent):
        def forbid(*args,**kwargs):raise AssertionError('No encoder during cached verification')
        model.protected_response.hierarchy.forward=forbid
    branch=child.direct_response.surface_additive;head=branch.coupled_free_adapter.output
    assert not bool(head.weight[:10].any()) and not bool(head.bias[:10].any())
    manifest=json.loads(a.manifest.read_text());source=next(s for s in manifest['sources'] if s['source_id']=='full_native_training')
    files=Files();data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    rows=[]
    with torch.no_grad():
        for index in (0,180,540):
            head.bias[:10].zero_()
            r=encoded['records'][index];sample=data['samples'][r['locator']['sample_index']];z=r['final_latent']
            b=pack_graphs([sample['frame']]);contact,_,_=restore(b.scene,sample['contact_packet'])
            _,px,pv=predict(parent,b,readout_contact=contact,final_latent=z)
            _,x,v=predict(child,b,readout_contact=contact,final_latent=z)
            ids=torch.where((b.scene.kind==1)&b.scene.movable)[0];bodies=torch.where(b.scene.body)[0]
            removed=max(float(x[:,ids,:3].abs().max()),float(v[:,ids,:3].abs().max()))
            assert removed<1e-12, 'Old material must be removed before its contact map'
            assert torch.equal(x[:,bodies],px[:,bodies]) and torch.equal(v[:,bodies],pv[:,bodies])
            head.bias[:10].zero_();head.bias[5]=.02
            _,loaded_x,loaded_v=predict(child,b,readout_contact=contact,final_latent=z)
            assert loaded_v[:,ids,:3].norm()>1e-12, 'Current loaded support must be representable'
            unloaded={**contact,'soft_rows':{**contact['soft_rows'],
                'normal_load':torch.zeros_like(contact['soft_rows']['normal_load'])}}
            _,unloaded_x,unloaded_v=predict(child,b,readout_contact=unloaded,final_latent=z)
            assert unloaded_v[:,ids,:3].abs().max()<1e-12 and unloaded_x[:,ids,:3].abs().max()<1e-12, 'Support direction must disappear when its current load disappears'
            head.bias[:10].copy_(torch.linspace(-.02,.02,10))
            _,ax,av=predict(child,b,readout_contact=contact,final_latent=z)
            error=float((ax[:,ids,:3]-sample['frame']['dt']*av[:,ids,:3]).abs().max())
            assert error<1e-12
            if branch.coupled_material_quadrature:
                head.bias[11:].copy_(torch.linspace(-.02,.02,10))
                _,qx,qv=predict(child,b,readout_contact=contact,final_latent=z)
                assert torch.equal(qv,av), 'Quadrature must not change endpoint velocities'
                bound=.125*sample['frame']['dt']*branch.last_contact_packet['cap']
                assert ((qx[:,ids,:3]-ax[:,ids,:3]).norm(dim=-1,keepdim=True)<=bound+1e-12).all()
                assert (qx[:,ids,:3]-ax[:,ids,:3]).norm()>1e-12
                head.bias[11:].zero_()
            rows.append(dict(query=index,all_material_prior_removed_max_error=removed,
                body_parent_bit_exact=True,all_material_position_velocity_error=error))
    from wp_vbd.material_velocity_scope import MaterialVelocityScope
    scope=MaterialVelocityScope(child,quadrature=branch.coupled_material_quadrature)
    _,_,audit=supervised_loss(child,sample,'cpu',final_latent=z,return_proposal=True)
    triangle=b.scene.triangles[0]
    edge=audit['proposal'].x[:,triangle[1]]-audit['proposal'].x[:,triangle[0]]
    edge.square().sum().backward()
    gradient=head.bias.grad[:10]
    assert torch.isfinite(head.bias.grad).all() and gradient.norm()>1e-12, 'Incident contact triangle must remain learnable'
    if branch.coupled_material_quadrature:assert head.bias.grad[11:].norm()>1e-12
    optimizer=torch.optim.AdamW([p for p in child.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.)
    optimizer.step();scope.check()
    source=next(s for s in manifest['sources'] if s['group']=='twist' and s['mode']=='raw')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    r=encoded['records'][0];frame=data['frames'][r['locator']['frame_index']]
    with torch.no_grad():
        _,first=raw_loss(parent,pack_graphs([frame]),final_latent=r['final_latent'])
        _,second=raw_loss(child,pack_graphs([frame]),final_latent=r['final_latent'])
    assert branch.last_integrated_fields is None and branch.last_contact_packet is None
    assert all(torch.equal(first[k],second[k]) for k in ('delta','velocity'))
    report=dict(status='PASS',queries=rows,incident_contact_triangle_material_gradient=float(gradient.norm()),
        bounded_quadrature=branch.coupled_material_quadrature,effective_parameters=scope.effective_parameters,
        contact_fraction_frozen_during_material_update=True,
        current_load_support_representable=True,no_retained_support_after_unloading=True,
        pure_twist_path_bit_exact=True,encoder_calls=0,native_calls=0,
        scope='Material learning over real vertices; contact trust remains on weighted ports. Complete independent rollouts still required.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
