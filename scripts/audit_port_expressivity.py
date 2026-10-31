"""Expose a symmetric-ring blind spot of two invariant scalar shape fields."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd.data import State
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.mixed_metric import FrozenMixedMetric,MetricTerm
from wp_vbd.response_operator import RelationLayout,skew
from wp_vbd.protected_response import ProtectedCoarse,metric_action

def ring_fixture():
    torch.set_num_threads(2);sys.modules['newton']=None;dtype=torch.float64;n=24
    theta=torch.arange(n,dtype=dtype)*(2*torch.pi/n)
    x=torch.stack((theta.cos(),theta.sin(),torch.zeros(n,dtype=dtype)),-1)[None]
    q=torch.zeros(1,n,4,dtype=dtype);q[...,3]=1
    state=State(x,q,torch.zeros_like(x),torch.zeros_like(x));mobile=torch.ones(n,dtype=torch.bool);dof=mobile[:,None].expand(-1,6)
    kind=torch.full((n,),3);ids=torch.stack((torch.arange(n),torch.arange(n).roll(-1)),-1)
    layout=RelationLayout(ids,kind,torch.full((n,),3),torch.arange(n),torch.zeros(n,dtype=torch.long),mobile)
    scene=SimpleNamespace(n=n,device=torch.device('cpu'),kind=kind,movable=mobile,dof=dof,layout=layout,mass=torch.ones(n,dtype=dtype),
        inertia=torch.eye(3,dtype=dtype)[None].repeat(n,1,1),length=2.,body_com=torch.zeros(n,3,dtype=dtype),rest_x=x[0],rest_q=q[0],
        metadata={'body_position_representation':'origin'},interaction_entities=[torch.arange(n)])
    metric=object.__new__(FrozenMixedMetric);metric.dof=dof
    metric.local=.1*torch.eye(6,dtype=dtype)[None,None].repeat(1,n,1,1)
    jac=torch.stack((-torch.eye(6,dtype=dtype),torch.eye(6,dtype=dtype)),1)[None,None].repeat(1,n,1,1,1)
    metric.terms=[MetricTerm(ids,jac,torch.full((1,n,6),100.,dtype=dtype))]
    rigid=torch.zeros(1,n,6,6,dtype=dtype);rigid[...,:3,:3]=scene.length*torch.eye(3,dtype=dtype)
    rigid[...,:3,3:]=-skew(x);rigid[...,3:,3:]=torch.eye(3,dtype=dtype)
    coarse=ProtectedCoarse(scene,metric,[(SimpleNamespace(ids=torch.arange(n)),rigid)])
    r=torch.zeros(1,n,6,dtype=dtype);r[0,:,0]=(3*theta).cos();r[0,:,1]=(3*theta).sin()
    w=torch.eye(6,dtype=dtype)[None,None].repeat(1,n,1,1);baseline=w/200.1;physical=-r/200.1
    relation=torch.zeros(1,n,32,dtype=dtype);relation[...,27]=1
    return scene,state,metric,coarse,r,w,baseline,physical,relation

def main():
    scene,state,metric,coarse,r,w,baseline,physical,relation=ring_fixture();n=scene.n;dtype=r.dtype
    stored=torch.load(ROOT/'checkpoints/shared_inverse_v18/shared_strict.pt',weights_only=True,map_location='cpu')
    full_model=MixedSolver(stored['config']['model']);full_model.load_state_dict(stored['model']);model=full_model.protected_response.double().eval()
    with torch.no_grad():
        h,_=model.encode(scene,state,physical,baseline,relation,.01);shape=1+.5*model.shape(h).tanh()
        raw=torch.zeros_like(rigid);raw[...,:3,:3]=scene.length*shape[...,:1,None]*torch.eye(3,dtype=dtype)
        raw[...,:3,3:]=-shape[...,1:,None]*skew(x);raw[...,3:,3:]=shape[...,1:,None]*torch.eye(3,dtype=dtype)
        projected=raw-coarse(metric_action(metric,raw))
        spread=float((shape-shape[:,:1]).abs().max());relative=float(projected.norm()/raw.norm())
        candidate=r[...,None]-coarse(metric_action(metric,r[...,None]))
        retained=float(candidate.norm()/r.norm());correlation=float((candidate[...,0]*r).sum()/r.square().sum())
    assert spread<1e-12 and relative<1e-12 and retained>.999 and correlation>.999
    eigen=.1+400*torch.sin(torch.tensor(3*torch.pi/n,dtype=dtype)).square()
    report={'status':'EXPRESSIVITY_COUNTEREXAMPLE_CONFIRMED','fixture':'Homogeneous 24-node ring with positive local-plus-spring metric and equal-norm harmonic-three load.',
        'scalar_shape_maximum_node_variation':spread,'learned_port_relative_norm_after_physical_projection':relative,
        'load_carried_direction_retained_fraction':retained,'load_carried_direction_residual_correlation':correlation,
        'missing_inverse_scale_relative_to_jacobi':float(200.1/eigen),'trained_checkpoint_step':stored['step'],
        'finding':'All invariant scalar inputs are identical across this symmetric ring, so both scalar shapes are constant for any weights in exact arithmetic. Their six rigid carriers lie in the protected rigid space and disappear. A projected load-vector carrier retains the missing harmonic.',
        'next_design_requirement':'Vector/tensor-conditioned port generation or hierarchical spatial kernels, with direction/phase capacity tests in addition to invariant algebra tests.',
        'scope':'Independent SPD graph capacity counterexample, not the full physical Michell demo, its nonlinear force law, or a claim about arbitrary floating-point amplification. No new model weights, data admission or quality acceptance.'}
    (ROOT/'reports/shared_inverse_v18/expressivity_counterexample.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
