"""Verify learned free-frame scope, contact protection and joint trust bounds."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--source-id',required=True)
    p.add_argument('--tangent-only',action='store_true')
    a=p.parse_args();sys.modules['warp']=sys.modules['newton']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.material_velocity_scope import MaterialVelocityScope
    from wp_vbd.contact_correction_cache import supervised_loss
    from train_surface_consolidation import Files,digest
    torch.set_num_threads(1)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'])
    def forbid(*a,**k):raise AssertionError('Frozen encoder must not run')
    model.protected_response.hierarchy.forward=forbid
    branch=model.direct_response.surface_additive;adapter=branch.coupled_free_adapter
    scope=MaterialVelocityScope(model,free_frame_only=True,tangent_only=a.tangent_only,train_conditioning=not a.tangent_only)
    source=next(s for s in json.loads(a.manifest.read_text())['sources'] if s['source_id']==a.source_id)
    if source['group']!='grasp' or source.get('split')!='training':raise ValueError('Training-only Native source required')
    files=Files();data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    record=next(r for r in encoded['records'] if r['split']=='training')
    sample=data['samples'][record['locator']['sample_index']];latent=record['final_latent'];h=sample['frame']['dt']
    captures={}
    def capture(module,args):
        captures['ids']=args[7]
        captures['cap']=module.independent_residual_fraction*module.budget_factor*args[8][:,args[7]]
    hook=branch.register_forward_pre_hook(capture)
    def query():return supervised_loss(model,sample,final_latent=latent,return_proposal=True)
    originals=[{k:v.detach().clone() for k,v in head.state_dict().items()} for head in (adapter.output,adapter.tangent_output)]
    with torch.no_grad():
        for head in (adapter.output,adapter.tangent_output):
            for parameter in head.parameters():parameter.zero_()
        query();prior=model.direct_response.last_surface_additive_fields.detach().clone()
        for head,state in zip((adapter.output,adapter.tangent_output),originals):head.load_state_dict(state)
        query();initial=model.direct_response.last_surface_additive_fields.detach().clone()
    optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-4,weight_decay=0.)
    gradients={}
    for update in range(2):
        optimizer.zero_grad(set_to_none=True);loss,_,audit=query();loss.backward()
        for name,head in (('normal',adapter.output),('tangent',adapter.tangent_output)):
            norm=sum(float(v.grad.square().sum()) for v in head.parameters() if v.grad is not None)**.5
            if a.tangent_only and name=='normal':assert norm==0
            else:assert norm>0 and all(torch.isfinite(v.grad).all() for v in head.parameters())
            gradients[name]=norm
        optimizer.step();scope.check()
    def check_bound():
        _,_,audit=query();ids=captures['ids'];gain=audit['independent_gain']
        delta=model.direct_response.last_surface_additive_fields-prior
        velocity=delta[:,ids,1,:3]/h
        quadrature=delta[:,ids,0,:3]-h*velocity
        cap=captures['cap']*gain
        over_v=float((velocity.norm(dim=-1,keepdim=True)-cap).max())
        over_q=float((quadrature.norm(dim=-1,keepdim=True)-h*branch.independent_residual_quadrature_fraction*cap).max())
        assert over_v<1e-10 and over_q<1e-12
        assert delta[:,audit['scene'].body].abs().max()==0
        protected=gain[...,0]==0
        assert protected.any() and delta[:,ids][protected].abs().max()==0
        return dict(velocity_bound_excess_m_s=over_v,quadrature_bound_excess_m=over_q,
            protected_vertices=int(protected.sum()),maximum_new_velocity_m_s=float(velocity.norm(dim=-1).max()))
    with torch.no_grad():
        trained=check_bound()
        if a.tangent_only:
            _,_,audit=query();scene=audit['scene'];seed=audit['seed'];ids=captures['ids']
            faces=scene.triangles[(scene.kind[scene.triangles]==1).all(-1)]
            points=seed.x[:,faces]
            area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
            normal=torch.zeros_like(seed.x).index_add(1,faces.flatten(),
                area[:,:,None].expand(-1,-1,3,-1).flatten(1,2))
            normal=torch.nn.functional.normalize(normal,dim=-1,eps=1e-12)[:,ids]
            added=model.direct_response.last_surface_additive_fields[:,ids]-initial[:,ids]
            normal_position=float((added[:,:,0,:3]*normal).sum(-1).abs().max())
            normal_velocity=float((added[:,:,1,:3]*normal).sum(-1).abs().max()/h)
            assert added.abs().max()>0 and normal_position<1e-12 and normal_velocity<1e-10
            trained.update(new_normal_position_m=normal_position,new_normal_velocity_m_s=normal_velocity)
        for head in (adapter.output,adapter.tangent_output):
            head.weight.fill_(100.);head.bias.fill_(-100.)
        for key,value in adapter.output.state_dict().items():value[~scope.allowed_rows]=scope.reference[key][~scope.allowed_rows]
        scope.check()
        saturated=check_bound()
    for key,value in model.state_dict().items():
        prefix='direct_response.surface_additive.coupled_free_adapter.'+('tangent_output.' if a.tangent_only else '')
        if not key.startswith(prefix):
            assert torch.equal(value,saved['model'][key]),key
    # Zero velocity budgets must not introduce sqrt/normalization NaNs.
    def zero_budget(module,args):return (*args[:8],torch.zeros_like(args[8]),*args[9:])
    zero=branch.register_forward_pre_hook(zero_budget,prepend=True)
    optimizer.zero_grad(set_to_none=True);loss,_,_=query();loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)
    zero.remove();hook.remove()
    try:MaterialVelocityScope(model,normal_fields_only=True)
    except ValueError:pass
    else:raise AssertionError('A tangent complement was accepted as normal-only fitting')
    result=dict(status='PASS',checkpoint_sha256=digest(a.checkpoint),source_id=a.source_id,
        effective_parameters=scope.effective_parameters,head_gradient_norms=gradients,
        tangent_only=a.tangent_only,old_normal_and_conditioning_exact=a.tangent_only,
        trained=trained,saturated=saturated,zero_budget_backward_finite=True,
        old_contact_robot_and_backbone_parameters_exact=True,normal_only_scope_rejected=True,
        native_calls=0,encoder_calls=0,optimizer_updates=2,
        scope='Real training-query scope and numerical checks; autonomous full-task gates remain required')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
