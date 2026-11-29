"""Round-trip independent VBD endpoints through the actual residual decoder.

Fixtures retain their recorded causal features for this algebra test. This
does not measure deployment quality or claim source-encoder compatibility.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--full-network',action='store_true')
    p.add_argument('--native-world',action='store_true')
    p.add_argument('--contact-hops',type=int,choices=range(-1,5))
    a=p.parse_args()
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict
    from wp_vbd.contact_correction_cache import restore,supervised_loss
    from wp_vbd.material_coefficient_targets import inverse_targets
    from wp_vbd.temporal_dynamics import PREFIX
    torch.set_num_threads(1);torch.manual_seed(20261124)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config=dict(saved['model_config'])
    if a.contact_hops is not None:config['direct_surface_residual_contact_hops']=a.contact_hops
    model=MixedSolver(config).eval();model.load_state_dict(saved['model'])
    model.requires_grad_(False)
    rows=[]
    for path,index in [('outputs/cloth_v46/own_panel_training_native_pairs.pt',0),
                       ('outputs/cloth_v46/cold_sources/grasp_02.pt',4),
                       ('outputs/cloth_v46/cold_sources/grasp_02.pt',0)]:
        sample=torch.load(ROOT/path,map_location='cpu',weights_only=True,mmap=True)['samples'][index]
        batch=pack_graphs([sample['frame']],'cpu');contact,_,_=restore(batch.scene,sample['contact_packet'])
        kwargs=dict(latent=sample['spatial_latent'],history=sample['history'],readout_contact=contact)
        with torch.no_grad():
            batch.parent_prediction,_,_=predict(model,batch,**kwargs)
            target=inverse_targets(model,batch,contact,residual_base=True,history=sample['history'])
            valid=target['valid'];count=int(valid.sum())
            history=sample['history'].get(PREFIX+'valid')
            past=int(history.sum()) if history is not None else 0
            if past==0:
                assert count==0,'Warm-up gate at zero history cannot emit a residual'
                rows.append(dict(path=path,index=index,valid_nodes=0,history=0,zero_gate_respected=True));continue
            assert count>0,'No decoder targets available in this fixture'
            def inject(module,args,output):
                return torch.cat((output[...,:16],torch.where(valid[...,None],target['logits'],output[...,16:32])),-1)
            hook=model.direct_response.surface_direction_head.register_forward_hook(inject)
            try:prediction,_,_=predict(model,batch,**kwargs)
            finally:hook.remove()
            ids=target['ids']
            x=float((prediction.x[:,ids]-target['target_position'])[valid].abs().max())
            v=float((prediction.v[:,ids]-target['target_velocity'])[valid].abs().max())
            assert x<1e-7 and v<1e-5,(x,v)
            rows.append(dict(path=path,index=index,valid_nodes=count,history=past,maximum_position_error_m=x,maximum_velocity_error_m_s=v))
    sample=torch.load(ROOT/'outputs/cloth_v46/own_panel_training_native_pairs.pt',map_location='cpu',weights_only=True,mmap=True)['samples'][0]
    model.config['direct_surface_coefficient_weight']=5.
    if a.native_world:model.config['direct_surface_coefficient_body_retarget']=False
    if a.full_network:model.requires_grad_(True)
    else:
        for part in ('endpoint_delta','residual_defect'):getattr(model.direct_response.surface_direction_head,part).requires_grad_(True)
    value,terms,_=supervised_loss(model,sample,'cpu',current_encoding=True)
    term=terms['surface_native_coefficient'];(value if a.full_network else term).backward()
    gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    norm=sum(float(g.square().sum()) for g in gradients)**.5
    assert norm>0 and all(bool(torch.isfinite(g).all()) for g in gradients)
    report=dict(status='PASS',round_trips=rows,coefficient_loss=float(term.detach()),gradient_norm=norm,
        full_network=a.full_network,native_world_coefficient_targets=a.native_world,contact_hops=a.contact_hops,
        coverage=float(terms['surface_native_coefficient_coverage']),native_calls=0,
        scope='Actual frozen-field decoder and short-history round trip; current-encoding coefficient gradients; full autonomous quality is separate')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
