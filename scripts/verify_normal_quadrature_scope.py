"""Check normal-only Native updates preserve all other learned fields."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','manifest','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--train-conditioning',action='store_true')
    parser.add_argument('--normal-fields',action='store_true',help='Check normal velocity and quadrature together')
    args=parser.parse_args()
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.material_velocity_scope import MaterialVelocityScope
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import state
    from train_surface_consolidation import Files,digest
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    model=MixedSolver(saved['model_config']).eval();model.load_state_dict(saved['model'])
    scope=MaterialVelocityScope(model,normal_quadrature_only=not args.normal_fields,
        normal_fields_only=args.normal_fields,train_conditioning=args.train_conditioning)
    def forbid(*a,**k):raise AssertionError('Frozen encoder must not run')
    model.protected_response.hierarchy.forward=forbid
    source=next(s for s in json.loads(args.manifest.read_text())['sources']
        if s['group']=='grasp' and s.get('split')=='training'
        and s.get('initial_history_policy')!='exact_own_committed_history_v1')
    files=Files();data=files.get(source['path'],source['sha256'])
    encoded=files.get(source['encoded_path'],source['encoded_sha256'])
    probe_time=2.5 if saved['model_config'].get('direct_surface_additive_independent_residual_free_drape_gate',False) else .7
    record=min((r for r in encoded['records'] if r['split']=='training'),
        key=lambda r:abs(data['samples'][r['locator']['sample_index']]['frame']['provenance']['time_start']-probe_time))
    sample=data['samples'][record['locator']['sample_index']];latent=record['final_latent']
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4,weight_decay=0)
    loss,_,audit=supervised_loss(model,sample,final_latent=latent,return_proposal=True)
    before=model.direct_response.last_surface_additive_fields.detach().clone()
    velocity=model.direct_response.last_velocity.detach().clone()
    conditioning_gradient=0.
    updates=2 if args.train_conditioning else 1
    for step in range(updates):
        if step:
            optimizer.zero_grad(set_to_none=True)
            loss,_,_=supervised_loss(model,sample,final_latent=latent)
        loss.backward()
        gradient=sum(float(p.grad.square().sum()) for p in scope.head.parameters())**.5
        assert gradient>0 and all(torch.isfinite(p.grad).all() for p in scope.head.parameters())
        if args.train_conditioning:
            conditioning_gradient=sum(float(p.grad.square().sum()) for n,p in model.named_parameters()
                if p.requires_grad and p.grad is not None and not n.startswith('direct_response.surface_additive.coupled_free_adapter.output.'))**.5
        optimizer.step();scope.check()
    if args.train_conditioning:assert conditioning_gradient>0
    with torch.no_grad():
        supervised_loss(model,sample,final_latent=latent)
        delta=model.direct_response.last_surface_additive_fields-before
        velocity_delta=model.direct_response.last_velocity-velocity
        if not args.normal_fields:assert torch.equal(velocity,model.direct_response.last_velocity)
        seed=state(sample['frame']['seed'],'cpu');scene=audit['scene']
        faces=scene.triangles[(scene.kind[scene.triangles]==1).all(-1)]
        points=seed.x[:,faces]
        area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
        normal=torch.zeros_like(seed.x).index_add(1,faces.flatten(),
            area[:,:,None].expand(-1,-1,3,-1).flatten(1,2))
        normal=torch.nn.functional.normalize(normal,dim=-1,eps=1e-12)
        position=delta[:,:,0,:3]
        tangent=position-(position*normal).sum(-1,keepdim=True)*normal
        assert position.abs().max()>0 and tangent.abs().max()<1e-13
        velocity_tangent=velocity_delta[:,:,:3]-(velocity_delta[:,:,:3]*normal).sum(-1,keepdim=True)*normal
        if args.normal_fields:
            assert velocity_delta.abs().max()>0 and velocity_tangent.abs().max()<1e-12
        for name,value in model.state_dict().items():
            prefix=('direct_response.surface_additive.coupled_free_adapter.' if args.train_conditioning else
                    'direct_response.surface_additive.coupled_free_adapter.output.')
            if not name.startswith(prefix):
                assert torch.equal(value,saved['model'][name]),name
        original=scope.head.bias.detach().clone()
        if args.normal_fields:
            model.direct_response.surface_additive.independent_normal_projection=False
        else:scope.head.bias[11]=1e-4
        try:MaterialVelocityScope(model,normal_quadrature_only=not args.normal_fields,normal_fields_only=args.normal_fields)
        except ValueError:pass
        else:raise AssertionError('An unrestricted non-normal field was accepted')
        if args.normal_fields:model.direct_response.surface_additive.independent_normal_projection=True
        scope.head.bias.copy_(original);scope.check()
    result=dict(status='PASS',checkpoint_sha256=digest(args.checkpoint),source_id=source['source_id'],
        source_query=record['locator']['sample_index'],effective_parameters=scope.effective_parameters,
        active_rows=torch.where(scope.allowed_rows)[0].tolist(),native_gradient_norm=gradient,
        raw_velocity_bit_identical=bool(torch.equal(velocity,model.direct_response.last_velocity)),all_other_parameters_exact=True,
        normal_velocity_trainable=args.normal_fields,maximum_new_tangent_velocity=float(velocity_tangent.abs().max()),
        maximum_new_position_m=float(position.norm(dim=-1).max()),
        maximum_new_tangent_m=float(tangent.abs().max()),mixed_quadrature_rejected=not args.normal_fields,
        unprojected_normal_law_rejected=args.normal_fields,
        native_calls=0,encoder_calls=0,optimizer_updates=updates,
        conditioning_trainable=args.train_conditioning,conditioning_gradient_norm=conditioning_gradient,
        scope='Raw learned-field restriction on one real query; full autonomous gates remain required')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
