"""Directional model covariance, units, zero gate and actual integration."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.vector_response import VectorInverseResponse,dimensionless_relations
from wp_vbd.protected_response import ProtectedCoarse,metric_action
from wp_vbd.mixed_metric import FrozenMixedMetric,MetricTerm
from wp_vbd.validation_policy import capped_selection
from verify_protected_response import fixture
from verify_inverse_response import kernel_checks,integration_checks
from audit_port_expressivity import ring_fixture

def unit_checks():
    scene,state,metric,blocks,relation,w,baseline=fixture();dt=.01
    relation=relation.clone();relation[...,9:18]=relation[...,9:18].abs()
    model=VectorInverseResponse().double();physical=torch.randn(1,scene.n,6,dtype=torch.float64)*scene.dof
    from wp_vbd.mixed_physics import mass_whitening
    def actual_condition(s,ss,step):
        e,v=torch.linalg.eigh(s.inertia);s.inverse_inertia_sqrt=v@torch.diag_embed(e.clamp_min(1e-10).rsqrt())@v.transpose(-1,-2)
        local=ss.x.new_zeros(1,s.n,6,6)
        local[...,:3,:3]=s.mass[None,:,None,None]/step**2*torch.eye(3,dtype=ss.x.dtype)
        rot=so3.matrix(ss.q);local[...,3:,3:]=rot@s.inertia@rot.transpose(-1,-2)/step**2
        white=mass_whitening(s,ss,step)
        matrix=white@(1.7*local)@white+torch.diag_embed((~s.dof).double())[None]+1e-6*torch.eye(6,dtype=ss.x.dtype)
        return torch.linalg.inv(matrix)
    baseline=actual_condition(scene,state,dt)
    m,l,t=3.,100.,7.;energy=m*l*l/(t*t)
    moved=SimpleNamespace(**scene.__dict__)
    for key in ('rest_x','body_com'):setattr(moved,key,getattr(scene,key)*l)
    moved.mass=scene.mass*m;moved.inertia=scene.inertia*(m*l*l);moved.length=scene.length*l
    ss=State(state.x*l,state.q,state.v*(l/t),state.omega/t)
    pp=physical.clone();pp[...,:3]*=l
    rel=relation.clone();kind=scene.layout.relation_kind
    mask=(kind==6)[None,:,None]&(torch.arange(9)[None,None]>=2)
    original=relation[...,9:18]
    rel[...,9:18]=torch.where(mask,original,torch.log1p(torch.expm1(original*10)*energy)/10)
    a=dimensionless_relations(scene,relation,dt);b=dimensionless_relations(moved,rel,dt*t)
    parameter_error=float((a[...,9:18]-b[...,9:18]).abs().max())
    h,f=model.encode(scene,state,physical,baseline,relation,dt)
    dofs=scene.dof[None,:,:,None]&scene.dof[None,:,None,:]
    scaled_baseline=actual_condition(moved,ss,dt*t)
    condition_error=float((scaled_baseline-baseline).abs().max());assert condition_error<1e-10
    hh,ff=model.encode(moved,ss,pp,scaled_baseline,rel,dt*t)
    ghost_h,ghost_features=model.encode(scene,state,physical,torch.where(dofs,baseline,baseline*123),relation,dt)
    assert torch.equal(ghost_features,f) and torch.equal(ghost_h,h)
    error=float((h-hh).abs().max());features=float((f-ff).abs().max())
    assert error<1e-9 and features<1e-9 and parameter_error<1e-10,(error,features,parameter_error)
    # Real contact coefficients: friction and dimensionless gaps are not energy.
    oldkind=scene.layout.relation_kind.clone();scene.layout.relation_kind[-1]=6
    relation[:,-1,11:14]=torch.tensor([.4,.01,.03],dtype=relation.dtype)
    contact=dimensionless_relations(scene,relation,dt)
    assert torch.equal(contact[:,-1,11:14],relation[:,-1,11:14]);scene.layout.relation_kind.copy_(oldkind)
    return {'material_parameter_error':parameter_error,'node_feature_error':features,'latent_error':error,'mass_length_time_scales':[m,l,t],
        'actual_whitening_inverse_error_under_unit_transform':condition_error,'whitening_definition':'Source mass_whitening: h times inverse mass/inertia square root',
        'dimensionless_contact_coefficients_preserved':True,'inactive_solve_padding_is_ignored_exactly':True,
        'scope':'Neural encoding unit covariance only. Whole nonlinear solver units, numeric regularizers and feasibility thresholds are not certified.'}

def selection_checks():
    reference={'accepted':True,'scenarios':[{'dataset':'large','objects':{'cloth':100.,'body':1.}},{'dataset':'small','objects':{'cloth':.01}}]}
    candidate=copy.deepcopy(reference);candidate['scenarios'][0]['objects']['cloth']=80.;candidate['scenarios'][1]['objects']['cloth']=.02
    score,details=capped_selection(candidate,reference);assert not details['eligible']
    assert 80+1+.02<100+1+.01
    better=copy.deepcopy(reference);better['scenarios'][0]['objects']['cloth']=90.
    value,details=capped_selection(better,reference);assert details['eligible'] and value<1
    return {'lower_raw_mean_with_hidden_regression_rejected':True,'balanced_improvement_admitted':True,'maximum_relative_increase':.05,'absolute_floor':1e-4}

def response_checks():
    scene,state,metric,blocks,relation,w,baseline=fixture();relation=relation.clone();relation[...,9:18].abs_()
    model=VectorInverseResponse().double();coarse=ProtectedCoarse(scene,metric,blocks)
    r=torch.randn(1,scene.n,6,dtype=torch.float64)*scene.dof
    physical=-(w@baseline@w@r[...,None])[...,0]
    result,valid=model(scene,state,r,w,baseline,relation,physical,coarse,metric,.01)
    assert bool(valid.all()) and torch.equal(result,physical)
    result.square().sum().backward();gate=float(model.factor.weight.grad.norm());assert gate>0
    with torch.no_grad():model.factor.bias.fill_(.2);model.ports.shape.weight.normal_(0,.05)
    model.zero_grad(set_to_none=True)
    def apply(value):return model(scene,state,value,w,baseline,relation,physical,coarse,metric,.01)[0]
    result=apply(r);result.square().sum().backward();gradient=float(model.ports.shape.weight.grad.norm());assert gradient>0
    assert bool(torch.isfinite(model.ports.shape.weight.grad).all())
    assert torch.count_nonzero(apply(torch.zeros_like(r)))==0
    changed=r.clone();changed[:,6:]*=3
    assert torch.equal(apply(changed)[:,:6],result[:,:6])
    rot=so3.matrix(so3.exp(torch.tensor([.4,-.2,.7],dtype=torch.float64)));transform=torch.block_diag(rot,rot)
    moved=SimpleNamespace(**scene.__dict__);moved.__dict__.pop('_protected_topology',None)
    moved.rest_x=(rot@scene.rest_x[...,None])[...,0]+torch.tensor([2.,-1.,.3])
    qr=so3.exp(torch.tensor([.4,-.2,.7],dtype=torch.float64));moved.rest_q=so3.multiply(qr,scene.rest_q)
    ss=State((rot@state.x[...,None])[...,0]+torch.tensor([2.,-1.,.3]),so3.multiply(qr,state.q),(rot@state.v[...,None])[...,0],(rot@state.omega[...,None])[...,0])
    mm=object.__new__(FrozenMixedMetric);mm.dof=scene.dof;mm.local=transform@metric.local@transform.T
    mm.terms=[MetricTerm(term.ids,term.jacobian@transform.T,term.weight) for term in metric.terms]
    mc=ProtectedCoarse(moved,mm,[(p,transform@z) for p,z in blocks])
    rr=(transform@r[...,None])[...,0];pp=(transform@physical[...,None])[...,0]
    b,valid=model(moved,ss,rr,w,transform@baseline@transform.T,relation,pp,mc,mm,.01)
    covariance=float((b-(transform@result[...,None])[...,0]).abs().max());assert bool(valid.all()) and covariance<1e-8,covariance
    # The symmetric ring blind spot is removed by the integrated model's ports.
    scene,state,metric,coarse,r,w,baseline,physical,relation=ring_fixture();model=VectorInverseResponse().double();model.mode='physical_vector'
    result,valid=model(scene,state,r,w,baseline,relation,physical,coarse,metric,.01)
    eigen=.1+400*torch.sin(torch.tensor(3*torch.pi/scene.n,dtype=torch.float64)).square()
    error=float((result+r/eigen).norm()/(r/eigen).norm());assert bool(valid.all()) and error<1e-5,error
    return {'zero_gate_matches_physical_exactly':True,'zero_gate_gradient':gate,'nonzero_gate_shape_gradient':gradient,
        'zero_residual_exact':True,'component_isolation_exact':True,'rotation_translation_covariance_error':covariance,
        'integrated_harmonic_physical_control_relative_error':error,'scope':'Positive response for frozen directions; residual-dependent direction generation does not imply symmetry of the full nonlinear Jacobian.'}

def main():
    torch.set_num_threads(2);sys.modules['newton']=None
    report={'status':'PASS','kernel':kernel_checks(),'units':unit_checks(),'selection':selection_checks(),'response':response_checks(),
        'actual_integration':integration_checks(ROOT/'configs/shared_vector_v19.json',ROOT/'checkpoints/shared_vector_v19/architecture_probe.pt',ROOT/'reports/shared_vector_v19')}
    report['implementation_sha256']={name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('vector_response.py','vector_ports.py','protected_response.py','inverse_response.py','mixed_solver.py','rod_solver.py','validation_policy.py')}
    (ROOT/'reports/shared_vector_v19/operator_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
