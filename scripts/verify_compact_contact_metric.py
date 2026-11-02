"""Frozen zero contact blocks may be omitted without dropping physical rows."""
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
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_system import ContactMetric
    from wp_vbd.protected_response import ProtectedCoarse
    from wp_vbd.surface_contact_anticipation import _metric_term as anticipation_term
    torch.set_num_threads(1);torch.manual_seed(106)
    dtype=torch.float64;batch=2;n=6
    owners=torch.tensor([[1,2,3,-1],[0,1,2,3],[1,1,2,-1],[2,3,4,5],[0,2,-1,-1],[1,3,4,-1]])
    weights=torch.rand(6,2,4,dtype=dtype)
    weights*=owners[:,None]>=0
    rigid=torch.zeros(6,2,dtype=torch.bool)
    for row in (1,4):
        rigid[row,0]=True;weights[row,0]=0;weights[row,0,0]=1;weights[row,1,0]=0
    weights=weights/weights.sum(-1,keepdim=True)
    mask=torch.zeros(n,dtype=torch.bool);mask[0]=True
    ports=PointPorts(owners,weights,rigid,torch.randn(6,2,3,dtype=dtype)*.03,mask)
    x=torch.randn(batch,n,3,dtype=dtype);q=torch.randn(batch,n,4,dtype=dtype)
    state=State(x,q,x*0,x*0);com=torch.randn(n,3,dtype=dtype)*.02
    point,jac=ports.geometry(state,com)
    factor=torch.randn(batch,6,3,3,dtype=dtype)
    material=factor.transpose(-1,-2)@factor
    active=torch.tensor([[True,False,True,False,False,False],[False,True,True,False,False,True]])
    material*=active[:,:,None,None]
    dof=torch.zeros(n,6,dtype=torch.bool);dof[:,0:3]=True;dof[0]=False
    local=torch.eye(6,dtype=dtype)[None,None].repeat(batch,n,1,1)
    full=ports.metric_term(jac,material);compact=ports.metric_term(jac,material,compact=True)
    assert len(compact.ids)==4 and len(full.ids)==6 and len(ports.owners)==6
    assert compact.topology_key is ports.metric_term(jac,2*material,compact=True).topology_key
    # Dense oracle coalesces each physical owner explicitly from endpoint
    # kinematics, independently of the sparse metric's repeated-slot logic.
    incidence=torch.zeros(batch,6,3,n*6,dtype=dtype)
    relative=jac[:,:,1]-jac[:,:,0]
    for row in range(6):
        for slot,owner in enumerate(owners[row].tolist()):
            if owner>=0:incidence[:,row,:,6*owner:6*owner+6]+=relative[:,row,slot]
    dense=torch.einsum('brci,brcd,brdj->bij',incidence,material,incidence)+torch.eye(n*6,dtype=dtype)
    flat_mask=dof.flatten().to(dtype)
    dense*=flat_mask[None,:,None]*flat_mask[None,None,:]
    basis=torch.eye(n*6,dtype=dtype).reshape(1,n,6,n*6).expand(batch,-1,-1,-1)
    sparse_metric=ContactMetric(local,[compact],dof)
    actual=sparse_metric(basis).reshape(batch,n*6,n*6)
    full_actual=ContactMetric(local,[full],dof)(basis).reshape(batch,n*6,n*6)
    dense_error=float((actual-dense).abs().max())
    assert torch.allclose(actual,dense,atol=2e-13,rtol=2e-13)
    assert torch.equal(actual,full_actual)
    expected=torch.stack([dense[:,6*i:6*i+6,6*i:6*i+6] for i in range(n)],1)
    assert torch.allclose(sparse_metric.diagonal,expected,atol=2e-13,rtol=2e-13)
    assert not bool(sparse_metric(torch.zeros(batch,n,6,1,dtype=dtype)).any())
    scene=SimpleNamespace(device=x.device,n=n,dof=dof,interaction_entities=[torch.arange(n)],metadata={})
    blocks=[(SimpleNamespace(ids=torch.arange(n)),torch.randn(batch,n,6,2,dtype=dtype),None,None,None)]
    initial=ProtectedCoarse(scene,sparse_metric,blocks)
    old_key=scene._protected_topology[0]
    # Same compact row count, different real-owner incidence. The cached
    # projection must rebuild even though no tensor shape changed.
    changed=material.clone();changed[:,4]=changed[:,0];changed[:,0]=0
    second=ports.metric_term(jac,changed,compact=True)
    assert len(second.ids)==len(compact.ids) and second.topology_key is not compact.topology_key
    second_metric=ContactMetric(local,[second],dof)
    cached=ProtectedCoarse(scene,second_metric,blocks)
    assert scene._protected_topology[0]!=old_key
    fresh_scene=SimpleNamespace(device=x.device,n=n,dof=dof,interaction_entities=[torch.arange(n)],metadata={})
    fresh=ProtectedCoarse(fresh_scene,second_metric,blocks)
    assert all(torch.equal(a[1],b[1]) for a,b in zip(cached.groups,fresh.groups))
    for current,metric in ((initial,sparse_metric),(cached,second_metric)):
        value=current.groups[0][1]
        gram=torch.einsum('bnip,bniq->bpq',value,metric(value))
        assert torch.allclose(gram,torch.eye(2,dtype=dtype)[None].expand(batch,-1,-1),atol=2e-12,rtol=2e-12)
    empty=ports.metric_term(jac,material*0,compact=True)
    assert empty.ids.shape==(0,4) and empty.jacobian.shape==(batch,0,3,4,6)
    assert not bool(empty.weight.any())
    rejected=[]
    for label,probe in (('differentiable_metric',material.clone().requires_grad_()),('nonfinite_metric',material+float('nan')),('negative_metric',-torch.eye(3,dtype=dtype)[None,None].repeat(batch,6,1,1))):
        try:ports.metric_term(jac,probe,compact=True)
        except ValueError:rejected.append(label)
        else:raise AssertionError(label)
    normals=torch.randn(batch,6,3,dtype=dtype)
    normal_rows=torch.einsum('brc,brsci->brsi',normals,ports.relative_jacobian(jac))
    weight=torch.rand(batch,6,dtype=dtype)*active
    candidates=SimpleNamespace(owners=owners)
    full_anticipated=anticipation_term(candidates,normal_rows,weight,compact=False)
    compact_anticipated=anticipation_term(candidates,normal_rows,weight,compact=True)
    assert len(compact_anticipated.ids)==4 and len(candidates.owners)==6
    assert compact_anticipated.topology_key is anticipation_term(candidates,normal_rows,2*weight,compact=True).topology_key
    dense_normal=torch.einsum('brc,brci->bri',normals,incidence)
    dense_anticipated=torch.einsum('bri,br,brj->bij',dense_normal,weight,dense_normal)+torch.eye(n*6,dtype=dtype)
    dense_anticipated*=flat_mask[None,:,None]*flat_mask[None,None,:]
    anticipated_metric=ContactMetric(local,[compact_anticipated],dof)
    actual_anticipated=anticipated_metric(basis).reshape(batch,n*6,n*6)
    full_anticipated_actual=ContactMetric(local,[full_anticipated],dof)(basis).reshape(batch,n*6,n*6)
    assert torch.equal(actual_anticipated,full_anticipated_actual)
    assert torch.allclose(actual_anticipated,dense_anticipated,atol=2e-13,rtol=2e-13)
    anticipated_diagonal=torch.stack([dense_anticipated[:,6*i:6*i+6,6*i:6*i+6] for i in range(n)],1)
    assert torch.allclose(anticipated_metric.diagonal,anticipated_diagonal,atol=2e-13,rtol=2e-13)
    previous=ProtectedCoarse(scene,anticipated_metric,blocks);old_key=scene._protected_topology[0]
    changed_weight=weight.clone();changed_weight[:,4]=changed_weight[:,0];changed_weight[:,0]=0
    changed_anticipated=anticipation_term(candidates,normal_rows,changed_weight,compact=True)
    assert len(changed_anticipated.ids)==4 and changed_anticipated.topology_key is not compact_anticipated.topology_key
    changed_metric=ContactMetric(local,[changed_anticipated],dof)
    cached_anticipated=ProtectedCoarse(scene,changed_metric,blocks)
    assert scene._protected_topology[0]!=old_key
    fresh_scene=SimpleNamespace(device=x.device,n=n,dof=dof,interaction_entities=[torch.arange(n)],metadata={})
    fresh_anticipated=ProtectedCoarse(fresh_scene,changed_metric,blocks)
    assert all(torch.equal(a[1],b[1]) for a,b in zip(cached_anticipated.groups,fresh_anticipated.groups))
    empty_anticipated=anticipation_term(candidates,normal_rows,weight*0,compact=True)
    assert empty_anticipated.ids.shape==(0,4) and empty_anticipated.jacobian.shape==(batch,0,1,4,6)
    for label,j,w in (('differentiable_anticipation_rows',normal_rows.clone().requires_grad_(),weight),
                      ('differentiable_anticipation_weights',normal_rows,weight.clone().requires_grad_())):
        try:anticipation_term(candidates,j,w,compact=True)
        except ValueError:rejected.append(label)
        else:raise AssertionError(label)
    result={'status':'FROZEN_CONTACT_COMPACTION_DENSE_OPERATOR_AND_CACHE_PASS','device':'cpu',
        'physical_candidate_rows':6,'retained_metric_rows':4,'batch_union_selection_verified':True,
        'repeated_owners_and_nonzero_com_dense_oracle_max_error':dense_error,'full_and_compact_operators_bitexact':True,
        'same_size_changed_incidence_cache_rebuild_matches_fresh_projection':True,
        'protected_basis_metric_orthonormality_verified':True,'zero_metric_empty_term_and_zero_residual_verified':True,
        'anticipation_batch_union_and_full_operator_bitexact':True,
        'anticipation_independent_dense_normal_operator_max_error':float((actual_anticipated-dense_anticipated).abs().max()),
        'anticipation_diagonal_dense_oracle_and_empty_term_verified':True,
        'anticipation_same_size_changed_incidence_cache_matches_fresh':True,
        'invalid_cases_rejected':rejected,'new_optimizer_updates':0,'new_training_admissions':0,
        'module_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Only identically zero frozen solve-metric rows are omitted. Constitutive forces, complete physical candidates, feasibility/merit rows and neural relations remain untouched. Full training windows and GPU budget require separate checks.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='module_sha256'},indent=2))


if __name__=='__main__':main()
