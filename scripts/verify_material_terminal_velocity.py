"""Prove material endpoint learning preserves the one-step displacement law."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','initial','manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu');a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    sys.modules['newton']=sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.material_velocity_scope import MaterialTerminalScope
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.free_material_observations import loss as observation_loss
    from wp_vbd.cached_dynamics import loss as raw_loss,pack_graphs
    from wp_vbd.surface_additive_response import terminal_velocity_with_fixed_displacement
    from train_surface_consolidation import Files
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(20261127)
    old=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    initial=torch.load(a.initial,map_location='cpu',weights_only=True,mmap=True)
    def load(saved):
        model=MixedSolver(saved['model_config']).to(a.device).eval();model.load_state_dict(saved['model']);model.requires_grad_(False)
        model.protected_response.hierarchy.forward=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No encoder in frozen terminal verification'))
        return model
    parent=load(old);model=load(initial);scope=MaterialTerminalScope(model)
    files=Files();sources=json.loads(a.manifest.read_text())['sources'];queries=[]
    for group,mode,count in (('grasp','material_observation',3),('grasp','contact',3),('bag','contact',3),('twist','raw',2)):
        source=next(s for s in sources if s['group']==group and s['mode']==mode and s.get('split')!='development')
        data=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
        records=[r for r in encoded['records'] if r['split']=='training']
        for index in sorted(set(i*(len(records)-1)//max(1,count-1) for i in range(count))):
            record=records[index];locator=record['locator']
            sample=data['samples'][locator['sample_index']] if mode!='raw' else dict(frame=data['frames'][locator['frame_index']])
            queries.append(dict(mode=mode,group=group,sample=sample,z=record['final_latent'].to(a.device)))
    def query(net,row):
        if row['mode']=='raw':
            value,detail=raw_loss(net,pack_graphs([row['sample']['frame']],a.device),final_latent=row['z'])
            return dict(value=value,delta=detail['delta'],velocity=detail['velocity'])
        if row['mode']=='material_observation':
            return supervised_loss(net,row['sample'],a.device,final_latent=row['z'],proposal_only=True)
        return supervised_loss(net,row['sample'],a.device,final_latent=row['z'],return_proposal=True)[2]
    reference=[]
    with torch.no_grad():
        for row in queries:
            before=query(parent,row);after=query(model,row)
            if row['mode']=='raw':
                for key in ('value','delta','velocity'):assert torch.equal(before[key],after[key]),('zero migration',row['group'],key)
                reference.append({k:v.detach().clone() for k,v in before.items()})
            else:
                for key in ('x','q','v','omega'):assert torch.equal(getattr(before['proposal'],key),getattr(after['proposal'],key)),('zero migration',row['group'],key)
                reference.append(before['proposal'].detach())
    observations=next(row for row in queries if row['mode']=='material_observation')
    optimizer=torch.optim.AdamW(scope.output_parameters,lr=1e-3,weight_decay=0.)
    gradient=[]
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        value,_=observation_loss(model,observations['sample'],a.device,observations['z']);value.backward()
        norm=sum(float(p.grad.square().sum()) for p in scope.output_parameters if p.grad is not None)**.5
        assert norm>0 and all(bool(torch.isfinite(p.grad).all()) for p in scope.output_parameters if p.grad is not None)
        gradient.append(norm);optimizer.step();scope.check()
    maximum_velocity_change=0.
    with torch.no_grad():
        for row,before in zip(queries,reference):
            after=query(model,row)
            if row['mode']=='raw':
                for key in ('value','delta','velocity'):assert torch.equal(before[key],after[key]),('twist changed',key)
            else:
                for key in ('x','q','omega'):assert torch.equal(getattr(before,key),getattr(after['proposal'],key)),('one-step position changed',row['group'],key)
                maximum_velocity_change=max(maximum_velocity_change,float((before.v-after['proposal'].v).abs().max()))
    assert maximum_velocity_change>1e-5
    # A saturated request must still preserve every pose; the lens budget is
    # tested separately below, including active clipping and zero excitation.
    with torch.no_grad():
        for head in model.direct_response.surface_additive.coupled_free_adapter.terminal_normal_output,model.direct_response.surface_additive.coupled_free_adapter.terminal_tangent_output:
            head.weight[:10].normal_(0,10);head.bias[:10].fill_(10)
        for row,before in zip(queries,reference):
            after=query(model,row)
            if row['mode']=='raw':assert torch.equal(before['delta'],after['delta']) and torch.equal(before['velocity'],after['velocity'])
            else:assert torch.equal(before.x,after['proposal'].x) and torch.equal(before.q,after['proposal'].q)
    for key,value in old['model'].items():assert torch.equal(value,model.state_dict()[key].detach().cpu()),key
    def bounded(value):return value/(1+value.norm(dim=-1,keepdim=True))
    previous=bounded(torch.randn(2,512,3,device=a.device,dtype=torch.float64))
    defect=bounded(torch.randn_like(previous));requested=bounded(20*torch.randn_like(previous)).requires_grad_()
    result=terminal_velocity_with_fixed_displacement(previous,defect,requested,previous.new_ones(2,512,1),.75)
    q=previous+.75*defect-result
    assert float(result.norm(dim=-1).max())<=1+1e-10 and float(q.norm(dim=-1).max())<=.75+1e-10
    result.square().sum().backward();assert bool(torch.isfinite(requested.grad).all())
    zero=previous.new_zeros(1,8,1);logits=previous.new_zeros(1,8,3,requires_grad=True)
    field=logits.tanh()*zero
    output=terminal_velocity_with_fixed_displacement(field,field,field,zero,.75)
    output.sum().backward();assert bool(torch.isfinite(logits.grad).all()) and not bool(output.count_nonzero())
    for magnitude in (1.,1e-12,1e-40):
        cap=previous.new_tensor(magnitude)
        old_v=previous.new_tensor([[[.8,0,0]]])*cap
        old_q=previous.new_tensor([[[.7,0,0]]])*cap
        request=previous.new_tensor([[[-.9,0,0]]])*cap
        end=terminal_velocity_with_fixed_displacement(old_v,old_q,request,cap,.75)
        assert float(((old_v+.75*old_q-end)/cap).norm())<=.75+1e-10
    report=dict(status='PASS',device=a.device,queries=len(queries),zero_migration_all_state_fields_bitexact=True,
        one_step_pose_and_angular_velocity_bitexact_after_learning=True,saturated_endpoint_pose_bitexact=True,
        pure_twist_fields_and_loss_bitexact=True,all_parent_tensors_unchanged=True,
        effective_parameters=scope.effective_parameters,gradient_norms=gradient,
        maximum_velocity_change_m_s=maximum_velocity_change,shared_velocity_and_quadrature_budgets_retained=True,
        zero_budget_backward_finite=True,native_calls=0,encoder_calls=0,
        positive_budget_scale_invariant_to_1e_minus40=True,
        scope='Real cached production contact composition plus trust-map verification. Future rollouts intentionally change through learned velocity; complete task gates remain required.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
