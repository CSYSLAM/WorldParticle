"""Check zero migration, actual-contact locality and native supervision gradients."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--contact-feature-source',choices=('material','legacy'),default='material')
    p.add_argument('--normal-authority',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--contact-version',type=int,choices=(1,2,3),default=1);a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import predict,encode
    from wp_vbd.contact_correction_cache import conditioning,restore,supervised_loss
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    parent=MixedSolver(saved['model_config']).to(a.device).eval();parent.load_state_dict(saved['model']);parent.requires_grad_(False)
    config={**saved['model_config'],'direct_surface_contact_response':True,'direct_surface_contact_feature_source':a.contact_feature_source,
        'direct_surface_residual_normal_authority':a.normal_authority}
    config['direct_surface_contact_response_version']=a.contact_version
    model=MixedSolver(config).to(a.device).eval();missing,extra=model.load_state_dict(saved['model'],strict=False)
    prefix='direct_response.surface_direction_head.contact_response.'
    expected={prefix+k for k in model.direct_response.surface_direction_head.contact_response.state_dict()}
    assert not extra and set(missing)==expected
    model.requires_grad_(False);head=model.direct_response.surface_direction_head;head.contact_response.requires_grad_(True)
    final=head.contact_response if isinstance(head.contact_response,torch.nn.Linear) else head.contact_response[-1]
    data=torch.load(a.data,map_location='cpu',weights_only=True,mmap=True);sample=data['samples'][len(data['samples'])//2]
    with torch.no_grad():
        batch,_,history=conditioning(parent,sample,a.device,current_encoding=True);scene=batch.scene;latent=encode(parent,batch)
        contact,_,_=restore(batch.scene,sample['contact_packet'])
        kw=dict(latent=latent,history=history,readout_contact=contact)
        before,_,_=predict(parent,batch,**kw);after,_,_=predict(model,batch,**kw)
        errors={k:float((getattr(before,k)-getattr(after,k)).abs().max()) for k in ('x','q','v','omega')}
        assert all(v==0 for v in errors.values()),errors
        parent_loss=supervised_loss(parent,sample,a.device,current_encoding=True)[0]
        new_loss=supervised_loss(model,sample,a.device,current_encoding=True)[0]
        torch.testing.assert_close(parent_loss,new_loss,atol=1e-12,rtol=0)
        ids=torch.where((batch.scene.kind==1)&batch.scene.movable)[0]
        active,fringe=head.driven_contact_neighborhood(batch.scene,batch.seed,contact,ids)
        assert active.any() and (~(active|fringe)).any()
        final.bias.fill_(.01)
        changed,_,_=predict(model,batch,**kw)
        for key in ('x','v'):
            diff=getattr(changed,key)-getattr(before,key)
            assert float(diff.abs().max())>0,key
            assert not diff[:,ids][~(active|fringe)].count_nonzero(),key
            noncloth=torch.where(batch.scene.kind!=1)[0]
            assert not diff[:,noncloth].count_nonzero(),key
        changed_mask=head.driven_contact_neighborhood(batch.scene,batch.seed,None,ids)
        assert not any(m.any() for m in changed_mask)
        zero_slip_max=None
        if a.contact_version==3:
            all_ids=head.graph(scene,ids)[0]
            bulk=batch.seed.x.new_zeros((*batch.seed.x.shape[:-1],6));bulk[...,:3]=bulk.new_tensor([.3,-.2,.1])
            _,slip=head.contact_context(scene,batch.seed,batch.start,sample['frame']['dt'],batch.features,all_ids,contact,bulk,return_tangent=True)
            zero_slip_max=float(slip.abs().max())
            assert zero_slip_max<1e-12,zero_slip_max
        if a.contact_feature_source=='legacy':
            observed=[]
            hook=head.contact_response.register_forward_pre_hook(lambda module,args:observed.append(args[0].clone()))
            predict(model,batch,**kw)
            parameter=next(head.residual_input.parameters());saved_parameter=parameter.clone()
            try:
                parameter.add_(.01);predict(model,batch,**kw)
            finally:
                parameter.copy_(saved_parameter);hook.remove()
            assert len(observed)==2 and torch.equal(*observed)
        final.bias.zero_()
    _,terms,_=supervised_loss(model,sample,a.device,current_encoding=True)
    objective=terms['contact_tangent_velocity']+terms['raw_contact_tangent_velocity']+.25*terms['raw_contact_tangent_position']
    objective.backward();grads=[p.grad for p in head.contact_response.parameters()]
    norm=sum(float(g.square().sum()) for g in grads)**.5
    assert norm>0 and all(torch.isfinite(g).all() for g in grads)
    for k,v in saved['model'].items():assert torch.equal(v,model.state_dict()[k].detach().cpu()),k
    report=dict(status='PASS',device=a.device,contact_feature_source=a.contact_feature_source,normal_authority=a.normal_authority,contact_version=a.contact_version,
        zero_migration_filtered_loss_error=float((parent_loss-new_loss).abs()),zero_migration_max_error=errors,active_nodes=int(active.sum()),blend_nodes=int(fringe.sum()),
        new_parameters=sum(p.numel() for p in head.contact_response.parameters()),contact_only_locality=True,
        no_contact_zero=True,old_tensors_unchanged=True,native_supervision_gradient_norm=norm,
        contact_features_independent_of_material_trunk=a.contact_feature_source=='legacy',
        zero_relative_motion_basis_max_m_s=zero_slip_max,
        added_physics_solves=0,added_network_backbone_calls=0,scope='Raw learned fields and supervision; full task quality not implied')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
