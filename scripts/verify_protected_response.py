"""Independent dense oracles and actual multi-type checks for the new response."""
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.mixed_metric import FrozenMixedMetric,MetricTerm
from wp_vbd.response_operator import RelationLayout
from wp_vbd.protected_response import ProtectedCoarse,InvariantPortResponse,metric_action
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import load_sample,select,controlled_start,external_inputs


def fixture():
    torch.manual_seed(739);dtype=torch.float64;n=12
    kind=torch.tensor([0,1,2,3,1,2]*2);mobile=torch.ones(n,dtype=torch.bool);mobile[[0,6]]=False
    dof=torch.cat((torch.ones(n,3,dtype=torch.bool),(kind>=2)[:,None].expand(-1,3)),1)&mobile[:,None]
    ids=torch.tensor([[i,i+1] for first in (0,6) for i in range(first,first+5)])
    layout=RelationLayout(ids,kind,torch.tensor([3,4,5,3,4]*2),torch.arange(10),torch.tensor([0]*5+[1]*5),mobile)
    x=torch.randn(1,n,3,dtype=dtype);q=so3.exp(.3*torch.randn_like(x));com=.03*torch.randn(n,3,dtype=dtype)*(kind>=2)[:,None]
    mass=(.5+torch.rand(n,dtype=dtype))*mobile
    scene=SimpleNamespace(n=n,device=torch.device('cpu'),kind=kind,movable=mobile,dof=dof,layout=layout,
        mass=mass,inertia=torch.eye(3,dtype=dtype)[None].repeat(n,1,1),length=2.,body_com=com,
        rest_x=x[0].clone(),rest_q=q[0].clone(),metadata={'body_position_representation':'origin'},
        interaction_entities=[torch.arange(6),torch.arange(6,12)])
    state=State(x,q,.1*torch.randn_like(x),.1*torch.randn_like(x))
    metric=object.__new__(FrozenMixedMetric);metric.dof=dof
    metric.local=torch.diag_embed((.2+torch.rand(1,n,6,dtype=dtype))*dof)
    j=torch.randn(1,10,3,2,6,dtype=dtype)*dof[ids][None,:,None]
    metric.terms=[MetricTerm(ids,j,torch.exp(6*torch.rand(1,10,3,dtype=dtype)))]
    blocks=[]
    for group in scene.interaction_entities:
        a=torch.randn(1,len(group),6,3,dtype=dtype)*dof[group][None,:,:,None]
        b=torch.randn(1,len(group),6,4,dtype=dtype)*dof[group][None,:,:,None];b[...,3]=a[...,1]
        plan=SimpleNamespace(ids=group)
        blocks.extend(((plan,a),(plan,b)))
    relation=.1*torch.randn(1,10,32,dtype=dtype);relation[...,27]=1
    whitening=torch.diag_embed(dof.double())[None]
    diagonal=metric.diagonal+torch.diag_embed((~dof).double())[None]
    baseline=torch.linalg.inv(diagonal)
    return scene,state,metric,blocks,relation,whitening,baseline


def algebra_checks():
    scene,state,metric,blocks,relation,w,baseline=fixture();n=scene.n
    identity=torch.eye(n*6,dtype=torch.float64).reshape(1,n,6,n*6)
    coarse=ProtectedCoarse(scene,metric,blocks)
    assert bool(coarse.valid.all())
    h=metric_action(metric,identity).reshape(n*6,n*6)
    c=coarse(identity).reshape(n*6,n*6)
    oracle=torch.zeros_like(c)
    for component in scene.interaction_entities:
        columns=[]
        for plan,z in blocks:
            if torch.equal(plan.ids,component):columns.append(torch.zeros(1,n,6,z.shape[-1],dtype=z.dtype).index_copy(1,plan.ids,z))
        z=torch.cat(columns,-1).reshape(n*6,-1)
        scale=(z*(h@z)).sum(0).clamp_min(1e-30).rsqrt();z=z*scale
        oracle+=z@torch.linalg.pinv(z.T@h@z,rtol=1e-12,hermitian=True)@z.T
    error=float((oracle-c).abs().max()/oracle.abs().max())
    projector=float((c@h@c-c).abs().max()/c.abs().max())
    assert error<1e-8 and projector<1e-8,(error,projector)
    assert [int(rank[0]) for rank in coarse.ranks]==[6,6]
    model=InvariantPortResponse().double().eval()
    residual=torch.randn(1,n,6,dtype=torch.float64)*scene.dof
    physical=-(w@baseline@w@residual[...,None])[...,0]
    def local(value):return model(scene,state,value,w,baseline,relation,physical,coarse,metric,.01)[0]
    zero=local(residual)
    assert torch.equal(zero,physical)
    zero.square().sum().backward()
    gradient=float(model.factor.weight.grad.norm());assert gradient>1e-12,gradient
    with torch.no_grad():model.factor.weight.normal_(0,.5);model.factor.bias.normal_(0,.3)
    model.zero_grad(set_to_none=True)
    local(residual).square().sum().backward()
    shape_gradient=float(model.shape.weight.grad.norm());assert shape_gradient>1e-12
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    # Dense derivative is an offline oracle at fixed features, never a solver path.
    matrix=-torch.autograd.functional.jacobian(local,residual,vectorize=True).reshape(n*6,n*6).detach()
    active=scene.dof.flatten();active_matrix=matrix[active][:,active]
    symmetry=float((matrix-matrix.T).abs().max())
    assert symmetry<1e-9,symmetry
    assert float(torch.linalg.eigvalsh(active_matrix).min())>0
    b0=(w@baseline@w)[0]
    # Compare generalized spectrum with the exact factor bound (.6^2,1.4^2).
    diagonal=torch.block_diag(*b0.unbind(0))[active][:,active]
    root=torch.linalg.cholesky(diagonal)
    left=torch.linalg.solve_triangular(root,active_matrix,upper=False)
    whitened=torch.linalg.solve_triangular(root,left.T,upper=False).T
    eigen=torch.linalg.eigvalsh(whitened)
    assert float(eigen.min())>=(1-model.bound)**2-1e-9
    assert float(eigen.max())<=(1+model.bound)**2+1e-9
    p=torch.eye(n*6,dtype=torch.float64)-c@h
    response=c+p@matrix@p.T
    physical_response=c+p@torch.block_diag(*b0.unbind(0))@p.T
    correction=response-physical_response
    far=float(correction[6:12,30:36].norm())
    assert far>1e-12,far
    assert float(correction[:36,36:].abs().max())==0
    singular=torch.linalg.svdvals(correction[:36,:36])
    neural_rank=int((singular>singular.max()*1e-9).sum())
    assert neural_rank<=6,neural_rank
    resolved=float((response@h@c-c).abs().max()/c.abs().max())
    assert resolved<1e-8,resolved
    assert torch.count_nonzero(local(torch.zeros_like(residual)))==0
    # Rigid coordinate change: both the metric and physical carriers rotate.
    rotation=so3.matrix(so3.exp(torch.tensor([.4,-.2,.7],dtype=torch.float64)))
    transform=torch.block_diag(rotation,rotation)
    moved=SimpleNamespace(**scene.__dict__);moved.__dict__.pop('_protected_topology',None)
    moved.rest_x=(rotation@scene.rest_x[...,None])[...,0]+torch.tensor([2.,-1.,.3])
    qr=so3.exp(torch.tensor([.4,-.2,.7],dtype=torch.float64))
    moved.rest_q=so3.multiply(qr,scene.rest_q)
    moved_state=State((rotation@state.x[...,None])[...,0]+torch.tensor([2.,-1.,.3]),so3.multiply(qr,state.q),(rotation@state.v[...,None])[...,0],(rotation@state.omega[...,None])[...,0])
    rotated_metric=object.__new__(FrozenMixedMetric);rotated_metric.dof=scene.dof
    rotated_metric.local=transform@metric.local@transform.T
    rotated_metric.terms=[MetricTerm(t.ids,t.jacobian@transform.T,t.weight) for t in metric.terms]
    rotated_blocks=[(plan,transform@z) for plan,z in blocks]
    rotated_coarse=ProtectedCoarse(moved,rotated_metric,rotated_blocks)
    rotated_residual=(transform@residual[...,None])[...,0]
    rotated_physical=(transform@physical[...,None])[...,0]
    output,valid=model(moved,moved_state,rotated_residual,w,transform@baseline@transform.T,relation,rotated_physical,rotated_coarse,rotated_metric,.01)
    covariance=float((output-(transform@local(residual)[...,None])[...,0]).abs().max())
    assert bool(valid.all()) and covariance<1e-8,covariance
    # Poisoning another disconnected component cannot alter this component.
    changed=State(state.x.clone(),state.q,state.v,state.omega);changed.x[:,6:]*=3
    other=model(scene,changed,residual,w,baseline,relation,physical,coarse,metric,.01)[0]
    assert torch.equal(other[:,:6],local(residual)[:,:6])
    permutation=torch.randperm(n);inverse=torch.argsort(permutation)
    permuted=SimpleNamespace(**scene.__dict__);permuted.__dict__.pop('_protected_topology',None)
    for name in ('kind','movable','dof','mass','inertia','body_com','rest_x','rest_q'):setattr(permuted,name,getattr(scene,name)[permutation])
    permuted.interaction_entities=[inverse[ids] for ids in scene.interaction_entities]
    old=scene.layout
    permuted.layout=RelationLayout(inverse[old.incidence],permuted.kind,old.relation_kind,old.pool,old.pool_component,permuted.movable)
    pm=object.__new__(FrozenMixedMetric);pm.dof=permuted.dof;pm.local=metric.local[:,permutation]
    pm.terms=[MetricTerm(inverse[t.ids],t.jacobian,t.weight) for t in metric.terms]
    pc=ProtectedCoarse(permuted,pm,[(SimpleNamespace(ids=inverse[p.ids]),z) for p,z in blocks])
    ps=State(*(getattr(state,k)[:,permutation] for k in ('x','q','v','omega')))
    output,_=model(permuted,ps,residual[:,permutation],w[:,permutation],baseline[:,permutation],relation,physical[:,permutation],pc,pm,.01)
    permutation_error=float((output-local(residual)[:,permutation]).abs().max())
    assert permutation_error<1e-9,permutation_error
    boundary=SimpleNamespace(**scene.__dict__)
    incidence=torch.cat((old.incidence,torch.tensor([[0,7]])))
    boundary.layout=RelationLayout(incidence,scene.kind,torch.cat((old.relation_kind,torch.tensor([3]))),torch.arange(11),torch.tensor([0]*5+[1]*6),scene.movable)
    edge_features=torch.cat((relation,relation[:,:1]),1)
    before,_=model.encode(boundary,state,physical,baseline,edge_features,.01)
    after,_=model.encode(boundary,changed,physical,baseline,edge_features,.01)
    assert torch.equal(before[:,1:6],after[:,1:6])
    return {'dense_coarse_oracle_relative_error':error,'projector_relative_error':projector,
        'retained_component_ranks':[6,6],'symmetry_error':symmetry,'generalized_response_eigenvalue_range':[float(eigen.min()),float(eigen.max())],
        'resolved_space_relative_error':resolved,'rotation_translation_covariance_error':covariance,
        'zero_factor_matches_physics_exactly':True,'zero_factor_nonzero_gate_gradient':gradient,
        'nonzero_factor_shape_gradient':shape_gradient,'zero_residual_exact':True,'component_isolation_exact':True,
        'permutation_equivariance_error':permutation_error,'shared_static_boundary_does_not_relay_conditioning':True,
        'four_edge_distant_node_neural_coupling_norm':far,'component_neural_correction_rank':neural_rank,
        'nonlocal_check_scope':'Architectural capacity at nonzero test gates, not proof that training has learned distant load transfer.'}


def integration_checks():
    cfg=json.loads((ROOT/'configs/shared_protected_v17.json').read_text())
    stored=torch.load(ROOT/'checkpoints/shared_protected_v17/architecture_probe.pt',weights_only=True,map_location='cpu')
    model=MixedSolver(cfg['model']).eval();model.load_state_dict(stored['model'])
    manifest=json.loads((ROOT/'reports/shared_protected_v17/data_manifest.json').read_text())
    rows=[]
    for row in manifest['scenes']:
        if row['split']!='validation':continue
        scene,states=load_sample(ROOT/row['path'],device='cpu')
        first=60;initial=controlled_start(scene,select(states,slice(first,first+1)),states,first)
        with torch.no_grad():
            a,da=model(scene,initial,scene.metadata['dt'],learned=False,**external_inputs(states,slice(first,first+1)))
            b,db=model(scene,initial,scene.metadata['dt'],learned=True,**external_inputs(states,slice(first,first+1)))
        assert bool(da['accepted'].all()) and bool(db['accepted'].all()),row['dataset_id']
        assert all(torch.equal(getattr(a,k),getattr(b,k)) for k in ('x','q','v','omega'))
        if a.history is not None:assert all(torch.equal(a.history[k],b.history[k]) for k in a.history)
        model.zero_grad(set_to_none=True)
        result,_=model(scene,initial,scene.metadata['dt'],**external_inputs(states,slice(first,first+1)))
        target=select(states,slice(first+1,first+2))
        ((result.x-target.x).square().mean()+(result.q-target.q).square().mean()).backward()
        grad=float(model.protected_response.factor.weight.grad.norm())
        assert grad>0 and all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
        rows.append({'dataset':row['dataset_id'],'same_shared_network':True,'accepted':True,'zero_head_matches_physical_state_and_history_exactly':True,'nonzero_factor_gradient':grad})
    return rows


def main():
    torch.set_num_threads(2);sys.modules['newton']=None
    result={'status':'PASS','algebra':algebra_checks(),'actual_mixed_and_rod_cases':integration_checks(),
        'scope':'Frozen-metric algebra and actual one-step multi-type integration. Not full trajectories, trained benefit, exact nonlinear derivatives, contact admission or realtime performance.'}
    result['implementation_sha256']={p:hashlib.sha256((ROOT/'src/wp_vbd'/p).read_bytes()).hexdigest() for p in ('protected_response.py','mixed_solver.py','rod_solver.py')}
    (ROOT/'reports/shared_protected_v17/operator_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
