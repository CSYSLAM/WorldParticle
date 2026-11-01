"""Independent projected-inverse oracle, invariants and actual integration."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.inverse_response import inverse_replacement,InversePortResponse
from wp_vbd.protected_response import ProtectedCoarse,metric_action
from wp_vbd.data import State
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_experiment import load_sample,select,controlled_start,external_inputs
from verify_protected_response import fixture

def kernel_checks():
    torch.manual_seed(741);dtype=torch.float64;n=4;k=6
    a=torch.randn(n*6,n*6,dtype=dtype);h=a@a.T+.1*torch.eye(n*6,dtype=dtype)
    # Deliberately nontriangular square root exercises the whitening contract.
    factor=torch.randn(1,n,6,6,dtype=dtype)+3*torch.eye(6,dtype=dtype)
    b0=torch.block_diag(*((factor@factor.transpose(-1,-2))[0].unbind()))
    u=torch.randn(1,n,6,k,dtype=dtype);flat=u.flatten(1,2)[0]
    gh=(flat.T@h@flat)[None];r=torch.randn(1,n,6,dtype=dtype)
    logit=torch.zeros(1,dtype=dtype,requires_grad=True)
    delta,valid,_=inverse_replacement(r,u,factor,gh,logit)
    assert bool(valid.all()) and torch.count_nonzero(delta)==0
    (delta*r).sum().backward();gradient=float(logit.grad.abs());assert gradient>0
    rows=[]
    for raw in (-30.,-.2,0.,.2,30.):
        delta,valid,g=inverse_replacement(r,u,factor,gh,torch.tensor([raw],dtype=dtype))
        assert bool(valid.all())
        gb=flat.T@torch.linalg.solve(b0,flat);scale=gb.trace().rsqrt();v=flat*scale
        gb=gb*scale.square();hh=gh[0]*scale.square();eye=torch.eye(k,dtype=dtype)
        b=gb+1e-8*eye;m=b+g[0]*(hh-gb)
        response=b0-v@torch.linalg.solve(b,v.T)+v@torch.linalg.solve(m,v.T)
        expected=(response-b0)@r.flatten();error=float((delta.flatten()-expected).abs().max())
        assert error<1e-8,error
        symmetry=float((response-response.T).abs().max());minimum=float(torch.linalg.eigvalsh(response).min())
        assert symmetry<1e-8 and minimum>0
        rows.append({'logit':raw,'gate':float(g[0]),'dense_oracle_error':error,'minimum_eigenvalue':minimum})
    # A missing soft direction needs about 100000 times the local response.
    u=torch.zeros(1,1,6,6,dtype=dtype);u[0,0,0,0]=1
    factor=torch.eye(6,dtype=dtype)[None,None];gh=torch.zeros(1,6,6,dtype=dtype);gh[0,0,0]=1e-5
    r=torch.zeros(1,1,6,dtype=dtype);r[0,0,0]=1
    delta,valid,g=inverse_replacement(r,u,factor,gh,torch.tensor([30.],dtype=dtype))
    amplification=float(1+delta[0,0,0]);assert bool(valid.all()) and amplification>99000
    return {'zero_gate_exact':True,'zero_gate_gradient':gradient,'dense_oracles':rows,'missing_slow_mode_amplification':amplification,'previous_factor_maximum':1.96,
        'scope':'Capacity at prescribed test gates, not a claim that training learned this gain.'}

def shared_checks():
    scene,state,metric,blocks,relation,w,baseline=fixture();coarse=ProtectedCoarse(scene,metric,blocks)
    model=InversePortResponse().double();r=torch.randn(1,scene.n,6,dtype=torch.float64)*scene.dof
    physical=-(w@baseline@w@r[...,None])[...,0]
    zero,valid=model(scene,state,r,w,baseline,relation,physical,coarse,metric,.01)
    assert bool(valid.all()) and torch.equal(zero,physical)
    zero.square().sum().backward();gradient=float(model.factor.weight.grad.norm());assert gradient>0
    with torch.no_grad():model.factor.weight.normal_(0,.05);model.factor.bias.fill_(.05);model.context[-1].weight.normal_(0,.03)
    model.zero_grad(set_to_none=True)
    def local(value):return model(scene,state,value,w,baseline,relation,physical,coarse,metric,.01)[0]
    local(r).square().sum().backward();shape=float(model.shape.weight.grad.norm());assert shape>0
    matrix=-torch.autograd.functional.jacobian(local,r,vectorize=True).reshape(scene.n*6,scene.n*6).detach()
    active=scene.dof.flatten();minimum=float(torch.linalg.eigvalsh(matrix[active][:,active]).min())
    symmetry=float((matrix-matrix.T).abs().max());assert minimum>0 and symmetry<1e-8
    eye=torch.eye(scene.n*6,dtype=torch.float64).reshape(1,scene.n,6,-1)
    h=metric_action(metric,eye).reshape(scene.n*6,-1);c=coarse(eye).reshape(scene.n*6,-1);p=torch.eye(len(c),dtype=c.dtype)-c@h
    response=c+p@matrix@p.T;resolved=float((response@h@c-c).abs().max());assert resolved<1e-8
    changed=State(state.x.clone(),state.q,state.v,state.omega);changed.x[:,6:]*=3
    other,_=model(scene,changed,r,w,baseline,relation,physical,coarse,metric,.01)
    assert torch.equal(other[:,:6],local(r)[:,:6])
    # Network context is scalar, so a coordinate change must preserve it.
    from wp_vbd import math3d as so3
    from wp_vbd.mixed_metric import FrozenMixedMetric,MetricTerm
    rot=so3.matrix(so3.exp(torch.tensor([.4,-.2,.7],dtype=torch.float64)));t=torch.block_diag(rot,rot)
    moved=SimpleNamespace(**scene.__dict__);moved.__dict__.pop('_protected_topology',None)
    shift=torch.tensor([2.,-1.,.3]);moved.rest_x=(rot@scene.rest_x[...,None])[...,0]+shift
    qr=so3.exp(torch.tensor([.4,-.2,.7],dtype=torch.float64));moved.rest_q=so3.multiply(qr,scene.rest_q)
    ms=State((rot@state.x[...,None])[...,0]+shift,so3.multiply(qr,state.q),(rot@state.v[...,None])[...,0],(rot@state.omega[...,None])[...,0])
    mm=object.__new__(FrozenMixedMetric);mm.dof=scene.dof;mm.local=t@metric.local@t.T;mm.terms=[MetricTerm(term.ids,term.jacobian@t.T,term.weight) for term in metric.terms]
    mc=ProtectedCoarse(moved,mm,[(plan,t@z) for plan,z in blocks]);mr=(t@r[...,None])[...,0];mp=(t@physical[...,None])[...,0]
    result,valid=model(moved,ms,mr,w,t@baseline@t.T,relation,mp,mc,mm,.01)
    covariance=float((result-(t@local(r)[...,None])[...,0]).abs().max());assert bool(valid.all()) and covariance<1e-8,covariance
    from wp_vbd.response_operator import RelationLayout
    permutation=torch.randperm(scene.n);inverse=torch.argsort(permutation)
    permuted=SimpleNamespace(**scene.__dict__);permuted.__dict__.pop('_protected_topology',None)
    for name in ('kind','movable','dof','mass','inertia','body_com','rest_x','rest_q'):setattr(permuted,name,getattr(scene,name)[permutation])
    permuted.interaction_entities=[inverse[ids] for ids in scene.interaction_entities];old=scene.layout
    permuted.layout=RelationLayout(inverse[old.incidence],permuted.kind,old.relation_kind,old.pool,old.pool_component,permuted.movable)
    pm=object.__new__(FrozenMixedMetric);pm.dof=permuted.dof;pm.local=metric.local[:,permutation]
    pm.terms=[MetricTerm(inverse[t.ids],t.jacobian,t.weight) for t in metric.terms]
    pc=ProtectedCoarse(permuted,pm,[(SimpleNamespace(ids=inverse[p.ids]),z) for p,z in blocks])
    ps=State(*(getattr(state,k)[:,permutation] for k in ('x','q','v','omega')))
    output,valid=model(permuted,ps,r[:,permutation],w[:,permutation],baseline[:,permutation],relation,physical[:,permutation],pc,pm,.01)
    permutation_error=float((output-local(r)[:,permutation]).abs().max());assert bool(valid.all()) and permutation_error<1e-9
    boundary=SimpleNamespace(**scene.__dict__);incidence=torch.cat((old.incidence,torch.tensor([[0,7]])))
    boundary.layout=RelationLayout(incidence,scene.kind,torch.cat((old.relation_kind,torch.tensor([3]))),torch.arange(11),torch.tensor([0]*5+[1]*6),scene.movable)
    edge_features=torch.cat((relation,relation[:,:1]),1)
    before,_=model.encode(boundary,state,physical,baseline,edge_features,.01)
    after,_=model.encode(boundary,changed,physical,baseline,edge_features,.01)
    assert torch.equal(before[:,1:6],after[:,1:6])
    return {'zero_gate_exact':True,'nonzero_gate_gradient':gradient,'nonzero_shape_gradient':shape,'response_symmetry_error':symmetry,'minimum_eigenvalue':minimum,
        'physical_resolved_space_error':resolved,'rotation_translation_covariance_error':covariance,'component_isolation_exact':True,
        'permutation_equivariance_error':permutation_error,'shared_static_boundary_does_not_relay_conditioning':True}

def integration_checks(config_path=None,checkpoint_path=None,directory=None):
    directory=directory or ROOT/'reports/shared_inverse_v18';cfg=json.loads((config_path or ROOT/'configs/shared_inverse_v18.json').read_text())
    stored=torch.load(checkpoint_path or ROOT/'checkpoints/shared_inverse_v18/architecture_probe.pt',weights_only=True,map_location='cpu')
    model=MixedSolver(cfg['model']).eval();model.load_state_dict(stored['model']);rows=[]
    for row in json.loads((directory/'data_manifest.json').read_text())['scenes']:
        if row['split']!='validation':continue
        scene,states=load_sample(ROOT/row['path'],device='cpu');first=60
        initial=controlled_start(scene,select(states,slice(first,first+1)),states,first)
        with torch.no_grad():
            a,da=model(scene,initial,scene.metadata['dt'],learned=False,**external_inputs(states,slice(first,first+1)))
            b,db=model(scene,initial,scene.metadata['dt'],learned=True,**external_inputs(states,slice(first,first+1)))
        assert bool(da['accepted'].all()) and bool(db['accepted'].all())
        assert all(torch.equal(getattr(a,k),getattr(b,k)) for k in ('x','q','v','omega'))
        if a.history is not None:assert all(torch.equal(a.history[k],b.history[k]) for k in a.history)
        model.zero_grad(set_to_none=True);out,_=model(scene,initial,scene.metadata['dt'],**external_inputs(states,slice(first,first+1)))
        target=select(states,slice(first+1,first+2));((out.x-target.x).square().mean()+(out.q-target.q).square().mean()).backward()
        gradient=float(model.protected_response.factor.weight.grad.norm());assert gradient>0
        assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
        rows.append({'dataset':row['dataset_id'],'zero_gate_state_and_history_bitexact':True,'gate_gradient':gradient})
    return rows

def main():
    torch.set_num_threads(2);sys.modules['newton']=None
    report={'status':'PASS','kernel':kernel_checks(),'shared_network':shared_checks(),'actual_integration':integration_checks(),
        'scope':'Frozen-metric capacity/invariant and initial integration checks; no training benefit, full-duration acceptance, contact or realtime claim.'}
    report['implementation_sha256']={name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('inverse_response.py','protected_response.py','mixed_solver.py','rod_solver.py')}
    (ROOT/'reports/shared_inverse_v18/operator_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
