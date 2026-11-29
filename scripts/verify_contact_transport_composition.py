"""Verify learned transport against the actual parent contact map, not raw N."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args();sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from wp_vbd.cached_dynamics import pack_graphs,loss as raw_loss
    from train_surface_consolidation import Files
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    config={**saved['model_config'],'direct_surface_additive_coupled_adapter_contact_transport':True}
    parent=MixedSolver({**config,'direct_surface_additive_coupled_adapter_contact_post_map':False}).eval().requires_grad_(False)
    child=MixedSolver({**config,'direct_surface_additive_coupled_adapter_contact_post_map':True}).eval().requires_grad_(False)
    for model in (parent,child):
        model.load_state_dict(saved['model'],strict=True)
        head=model.direct_response.surface_additive.coupled_free_adapter.output
        with torch.no_grad():head.weight[10].zero_();head.bias[10].zero_()
        def forbid(*a,**kw):raise AssertionError('Frozen encoding only')
        model.protected_response.hierarchy.forward=forbid
    branch=child.direct_response.surface_additive;head=branch.coupled_free_adapter.output
    captured={};branch.register_forward_pre_hook(lambda module,a:captured.update(arguments=a))
    files=Files();manifest=json.loads(args.manifest.read_text())
    source=next(s for s in manifest['sources'] if s['source_id']=='full_native_training')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    def evaluate(model,sample,z):
        return supervised_loss(model,sample,'cpu',final_latent=z,return_fields=True)[2]
    def motion(audit):
        scene,state,start,h,features=captured['arguments'][:5];contact=captured['arguments'][6]
        p=branch.last_contact_packet
        velocity=child.direct_response.last_seed_velocity+audit['filtered_fields'][:,:,0]/h
        _,t=SurfaceDynamicsDecoder.contact_context(scene,state,start,h,features,p['graph_ids'],contact,
            velocity,return_tangent=True,friction_only=True)
        return t[:,p['outputs']].norm()
    rows=[]
    with torch.no_grad():
        for index in (180,360,540):
            record=encoded['records'][index];sample=data['samples'][record['locator']['sample_index']];z=record['final_latent']
            head.bias[10]=0.
            original=evaluate(parent,sample,z);zero=evaluate(child,sample,z)
            assert torch.equal(original['filtered_fields'],zero['filtered_fields']), 'Zero migration must preserve the actual mapped fields'
            before=motion(zero)
            head.bias[10]=.4
            active=evaluate(child,sample,z);after=motion(active)
            assert after<before, (index,float(before),float(after))
            assert active['sweeps']==zero['sweeps'], 'No additional contact iterations'
            assert active['learned_contact_after_parent']
            rows.append(dict(query=index,zero_migration_bit_exact=True,
                interval_tangent_norm_before=float(before),interval_tangent_norm_after=float(after),
                contact_sweeps_unchanged=True))
    head.bias.requires_grad_(True)
    audit=evaluate(child,sample,z);audit['filtered_fields'].square().sum().backward()
    assert torch.isfinite(head.bias.grad).all() and head.bias.grad[10].abs()>0
    source=next(s for s in manifest['sources'] if s['group']=='twist' and s['mode']=='raw')
    data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    r=encoded['records'][0];frame=data['frames'][r['locator']['frame_index']]
    with torch.no_grad():
        _,first=raw_loss(parent,pack_graphs([frame]),final_latent=r['final_latent'])
        _,second=raw_loss(child,pack_graphs([frame]),final_latent=r['final_latent'])
    assert branch.last_contact_packet is None and branch.last_adapter_contact is None, 'No stale coupled packet in a prescribed sheet'
    assert all(torch.equal(first[k],second[k]) for k in ('delta','velocity'))
    report=dict(status='PASS',queries=rows,contact_fraction_gradient=float(head.bias.grad[10]),
        pure_twist_path_bit_exact=True,stale_contact_packet_cleared=True,encoder_calls=0,native_calls=0,
        scope='Same-input actual deployment map checks; full autonomous tasks remain required')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
