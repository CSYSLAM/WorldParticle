"""Qualify the vector-port component without claiming an integrated model."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.inverse_response import energy_gram,inverse_replacement
from wp_vbd.protected_response import metric_action,ProtectedCoarse
from wp_vbd.response_operator import RelationLayout
from wp_vbd.vector_ports import SharedVectorPorts
from audit_port_expressivity import ring_fixture
from verify_protected_response import fixture

def main():
    torch.set_num_threads(2);torch.manual_seed(744);sys.modules['newton']=None
    model=SharedVectorPorts().double()
    scene,state,metric,coarse,r,w,baseline,physical,relation=ring_fixture()
    h=torch.zeros(1,scene.n,32,dtype=torch.float64)
    raw=model(scene,state,physical,h,relation,.01);u=raw-coarse(metric_action(metric,raw))
    retained=float(u[...,0].norm()/physical.norm());assert retained>.999
    factor=torch.linalg.cholesky(baseline)
    gh=energy_gram(scene,metric,u)
    zero,valid,_=inverse_replacement(r,u,factor,gh,torch.zeros(1,dtype=torch.float64))
    assert bool(valid.all()) and torch.count_nonzero(zero)==0
    # A prescribed physical gate is a positive control, not trained benefit.
    delta,valid,_=inverse_replacement(r,u,factor,gh,torch.full((1,),30.,dtype=torch.float64))
    eigen=.1+400*torch.sin(torch.tensor(3*torch.pi/scene.n,dtype=torch.float64)).square()
    expected=r/eigen;actual=r/200.1+delta
    relative=float((actual-expected).norm()/expected.norm());assert bool(valid.all()) and relative<1e-5,relative
    scene,state,metric,blocks,relation,w,baseline=fixture()
    physical=torch.randn(1,scene.n,6,dtype=torch.float64)*scene.dof
    h=torch.randn(1,scene.n,32,dtype=torch.float64)
    with torch.no_grad():model.shape.weight.normal_(0,.1);model.shape.bias.normal_(0,.1)
    out=model(scene,state,physical,h,relation,.01)
    rot=so3.matrix(so3.exp(torch.tensor([.3,-.5,.7],dtype=torch.float64)));t=torch.block_diag(rot,rot)
    rotated=State((rot@state.x[...,None])[...,0],state.q,(rot@state.v[...,None])[...,0],(rot@state.omega[...,None])[...,0])
    p=(t@physical[...,None])[...,0];result=model(scene,rotated,p,h,relation,.01)
    covariance=float((result-t@out).abs().max());assert covariance<1e-12
    permutation=torch.randperm(scene.n);inverse=torch.argsort(permutation);ps=SimpleNamespace(**scene.__dict__)
    ps.movable=scene.movable[permutation];ps.dof=scene.dof[permutation]
    old=scene.layout;ps.layout=RelationLayout(inverse[old.incidence],scene.kind[permutation],old.relation_kind,old.pool,old.pool_component,ps.movable)
    moved=State(*(getattr(state,k)[:,permutation] for k in ('x','q','v','omega')))
    result=model(ps,moved,physical[:,permutation],h[:,permutation],relation,.01)
    permutation_error=float((result-out[:,permutation]).abs().max());assert permutation_error<1e-12
    other=physical.clone();other[:,6:]*=10
    assert torch.equal(model(scene,state,other,h,relation,.01)[:,:6],out[:,:6])
    boundary=SimpleNamespace(**scene.__dict__);incidence=torch.cat((old.incidence,torch.tensor([[0,7]])))
    boundary.layout=RelationLayout(incidence,scene.kind,torch.cat((old.relation_kind,torch.tensor([3]))),torch.arange(11),torch.tensor([0]*5+[1]*6),scene.movable)
    edge_features=torch.cat((relation,relation[:,:1]),1)
    a=model(boundary,state,physical,h,edge_features,.01);b=model(boundary,state,other,h,edge_features,.01)
    assert torch.equal(a[:,1:6],b[:,1:6])
    coarse=ProtectedCoarse(scene,metric,blocks);r=torch.randn_like(physical)*scene.dof
    raw=model(scene,state,physical,h,relation,.01);u=raw-coarse(metric_action(metric,raw));gh=energy_gram(scene,metric,u)
    delta,valid,_=inverse_replacement(r,u,torch.linalg.cholesky(baseline),gh,torch.tensor([.1],dtype=torch.float64))
    assert bool(valid.all());(delta*r).sum().backward()
    grad=float(model.shape.weight.grad.norm());assert grad>0 and bool(torch.isfinite(model.shape.weight.grad).all())
    zero,valid,_=inverse_replacement(torch.zeros_like(r),u,torch.linalg.cholesky(baseline),gh,torch.tensor([.1],dtype=torch.float64))
    assert bool(valid.all()) and torch.count_nonzero(zero)==0
    report={'status':'CPU_COMPONENT_PROBE_PASS','component':'SharedVectorPorts','neural_parameters':sum(p.numel() for p in model.parameters()),
        'optimizer_updates':0,'integrated_in_v18':False,'zero_gate_exact':True,'zero_residual_even_with_velocity_ports':True,'harmonic_three_retained_fraction':retained,
        'harmonic_three_physical_gate_inverse_relative_error':relative,'rotation_covariance_error':covariance,'permutation_error':permutation_error,
        'disconnected_component_isolation_exact':True,'shared_static_boundary_isolation_exact':True,'shape_gradient':grad,
        'implementation_sha256':hashlib.sha256((ROOT/'src/wp_vbd/vector_ports.py').read_bytes()).hexdigest(),
        'comparison_protocol_required':'Compare learned vector shapes/gates against both zero-gate initialization and the same physical vector subspace with unlearned shapes and prescribed metric gate. Physical subspace benefits alone are not neural learning gains.',
        'scope':'Direction-capacity and algebra prototype only. Not an integrated trained checkpoint, CUDA/backward qualification, full nonlinear rollout, contact or realtime acceptance.'}
    (ROOT/'reports/shared_inverse_v18/vector_port_probe.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
