"""Independent dense action/backward and zero-row compaction checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.mixed_metric import MetricTerm,frozen_contact_term
    from wp_vbd.rigid_contact_system import ContactMetric
    from wp_vbd.protected_response import ProtectedCoarse
    torch.set_num_threads(1);torch.manual_seed(150)
    cases=[]
    for dtype in (torch.float32,torch.float64):
        batch,n,rows,channels=2,7,8,3
        # Include repeated owners and a completely prescribed world entity.
        owners=torch.tensor([[0,1],[1,2],[2,2],[2,3],[3,4],[4,5],[5,6],[1,6]])
        dof=torch.ones(n,6,dtype=torch.bool);dof[6]=False;dof[0,3:]=False
        jac=torch.randn(batch,rows,channels,2,6,dtype=dtype,requires_grad=True)
        weights=torch.rand(batch,rows,channels,dtype=dtype,requires_grad=True)
        local=torch.eye(6,dtype=dtype)[None,None].repeat(batch,n,1,1)
        tolerance=3e-5 if dtype==torch.float32 else 3e-12
        for columns in (1,6,11):
            value=torch.randn(batch,n,6,columns,dtype=dtype,requires_grad=True)
            mask=dof.flatten().to(dtype)
            # Assemble each complete physical row in a global dense matrix,
            # coalescing duplicate owners before any quadratic contraction.
            incidence=jac.new_zeros(batch,rows,channels,n*6)
            for row in range(rows):
                for slot,owner in enumerate(owners[row].tolist()):
                    incidence[:,row,:,owner*6:owner*6+6]+=jac[:,row,:,slot]
            flat=incidence.reshape(batch,rows*channels,n*6)
            dense=flat.transpose(-1,-2)@torch.diag_embed(weights.flatten(1))@flat
            dense=(dense+torch.eye(n*6,dtype=dtype))*mask[None,:,None]*mask[None,None,:]
            expected=(dense@value.reshape(batch,n*6,columns)).reshape_as(value)
            metric=ContactMetric(local,[MetricTerm(owners,jac,weights)],dof)
            actual=metric(value)
            assert torch.allclose(actual,expected,atol=tolerance,rtol=tolerance)
            probe=torch.randn_like(actual)
            inputs=(value,jac,weights)
            actual_grad=torch.autograd.grad((actual*probe).sum(),inputs,retain_graph=True)
            expected_grad=torch.autograd.grad((expected*probe).sum(),inputs)
            for a,b in zip(actual_grad,expected_grad):
                assert torch.allclose(a,b,atol=tolerance,rtol=tolerance)
            # The original block diagonal uses each owner slot separately;
            # compare that contract explicitly for repeated-owner rows.
            old_diagonal=local.clone()
            for row in range(rows):
                for slot,owner in enumerate(owners[row].tolist()):
                    block=jac[:,row,:,slot]
                    old_diagonal[:,owner]+=block.transpose(-1,-2)@torch.diag_embed(weights[:,row])@block
            old_diagonal*=dof[None,:,:,None]*dof[None,:,None,:]
            assert torch.allclose(metric.diagonal,old_diagonal,atol=tolerance,rtol=tolerance)
            cases.append({'dtype':str(dtype),'columns':columns,
                'dense_action_max_error':float((actual-expected).abs().max().detach()),
                'dense_gradient_max_errors':[float((a-b).abs().max()) for a,b in zip(actual_grad,expected_grad)],
                'original_slot_diagonal_max_error':float((metric.diagonal-old_diagonal).abs().max().detach())})

    jac=jac.detach();weights=weights.detach()
    # Different nonzero channels and batches must select the union of rows.
    weights.zero_();weights[0,0,0]=2.;weights[1,3,2]=3.;weights[1,6,1]=4.
    candidates=SimpleNamespace(owners=owners)
    original_owners=owners.clone();original_jac=jac.clone();original_weights=weights.clone()
    kwargs={'compact':True,'cache_name':'_selection'}
    full=frozen_contact_term(candidates,jac,weights,compact=False,cache_name='_selection')
    compact=frozen_contact_term(candidates,jac,weights,**kwargs)
    assert torch.equal(compact.ids,owners[[0,3,6]])
    assert compact.topology_key is frozen_contact_term(candidates,jac,weights*2,**kwargs).topology_key
    value=torch.randn(batch,n,6,6,dtype=dtype,requires_grad=True)
    full_metric=ContactMetric(local,[full],dof);compact_metric=ContactMetric(local,[compact],dof)
    assert torch.equal(full_metric(value),compact_metric(value))
    assert torch.equal(full_metric.diagonal,compact_metric.diagonal)
    full_grad=torch.autograd.grad(full_metric(value).square().sum(),value)[0]
    compact_grad=torch.autograd.grad(compact_metric(value).square().sum(),value)[0]
    assert torch.equal(full_grad,compact_grad)
    scene=SimpleNamespace(device=value.device,n=n,dof=dof,interaction_entities=[torch.arange(n)],metadata={})
    blocks=[(SimpleNamespace(ids=torch.arange(n)),torch.randn(batch,n,6,2,dtype=dtype),None,None,None)]
    ProtectedCoarse(scene,compact_metric,blocks);old_key=scene._protected_topology[0]
    changed=weights.clone();changed[:,4]=changed[:,0];changed[:,0]=0
    second=frozen_contact_term(candidates,jac,changed,**kwargs)
    assert len(second.ids)==len(compact.ids) and second.topology_key is not compact.topology_key
    cached=ProtectedCoarse(scene,ContactMetric(local,[second],dof),blocks)
    assert scene._protected_topology[0]!=old_key
    fresh_scene=SimpleNamespace(device=value.device,n=n,dof=dof,interaction_entities=[torch.arange(n)],metadata={})
    fresh=ProtectedCoarse(fresh_scene,ContactMetric(local,[second],dof),blocks)
    assert all(torch.equal(a[1],b[1]) for a,b in zip(cached.groups,fresh.groups))
    # Retained owner incidence changing at the same selected indices also
    # requires a fresh topology identity.
    candidates.owners=owners.clone();candidates.owners[4,0]=0
    changed_owners=frozen_contact_term(candidates,jac,changed,**kwargs)
    assert changed_owners.topology_key is not second.topology_key
    empty=frozen_contact_term(candidates,jac,weights*0,**kwargs)
    assert empty.ids.shape==(0,2) and empty.jacobian.shape==(batch,0,channels,2,6)
    assert torch.equal(ContactMetric(local,[empty],dof)(value),ContactMetric(local,[],dof)(value))
    rejected=[]
    for name,j,w in [('differentiable_rows',jac.clone().requires_grad_(),weights),
                     ('differentiable_weights',jac,weights.clone().requires_grad_()),
                     ('nonfinite_zero_row',jac.clone(),weights),('nonfinite_weight',jac,weights.clone())]:
        if name=='nonfinite_zero_row':j[:,1]=float('nan')
        if name=='nonfinite_weight':w[:,1]=float('nan')
        try:frozen_contact_term(candidates,j,w,**kwargs)
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    assert torch.equal(owners,original_owners) and torch.equal(jac,original_jac) and torch.equal(weights,original_weights)
    result={'status':'RIGID_METRIC_DENSE_BACKWARD_AND_FROZEN_COMPACTION_PASS','device':'cpu','cases':cases,
        'physical_candidate_rows':rows,'retained_metric_rows':len(compact.ids),
        'full_and_compact_action_diagonal_and_value_gradients_bitexact':True,
        'batch_channel_union_and_empty_metric_verified':True,
        'same_size_selection_and_owner_changes_invalidate_topology':True,
        'cached_projection_matches_fresh':True,'input_geometry_and_weights_unchanged':True,
        'invalid_cases_rejected':rejected,'new_optimizer_updates':0,'new_training_admissions':0,
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'src/wp_vbd/mixed_metric.py',ROOT/'src/wp_vbd/rigid_contact_system.py',ROOT/'src/wp_vbd/contact_anticipation.py']},
        'scope':'Algebraic sparse metric memory change, independent dense action/input and row-parameter gradients. Complete native training windows, large-scene memory and CUDA admission remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
