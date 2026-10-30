"""Independent rigid-motion, derivative, path-bound and norm-overflow checks."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from wp_vbd import math3d as so3
from wp_vbd.collective_retraction import retract
from wp_vbd.data import State
from wp_vbd.mixed_experiment import load_sample,select,clip_gradient_norm_fp64
from wp_vbd.mixed_solver import apply_update,geometry_scale

def main():
    torch.manual_seed(21);torch.use_deterministic_algorithms(True)
    device='cuda:0';dtype=torch.float64
    x=torch.tensor([[[0,0,2],[0,1,2],[1,0,2],[1,1,2],[2,0,2],[2,1,2]]],device=device,dtype=dtype)
    q=x.new_tensor([0,0,0,1]).expand(1,6,4)
    fixed=torch.tensor([False,False,True,True,True,True],device=device)
    scene=SimpleNamespace(movable=fixed,mass=x.new_ones(6),cloth_retraction_components=[torch.where(fixed)[0]])
    state=State(x,q,torch.zeros_like(x),torch.zeros_like(x))
    w=x.new_tensor([0,.7,0]);anchor=x.new_tensor([0,0,2]);velocity=torch.linalg.cross(w.expand_as(x),x-anchor)
    update=torch.cat((velocity,torch.zeros_like(velocity)),-1)
    expected=anchor+so3.rotate(so3.exp(w),x-anchor)
    actual=retract(scene,state,update)
    rotation_error=float((expected-actual).abs().max())
    distances=torch.cdist(x,x);distance_error=float((torch.cdist(actual,actual)-distances).abs().max())
    assert rotation_error<1e-12 and distance_error<1e-12,(rotation_error,distance_error)
    assert torch.equal(retract(scene,state,update*0),x)
    epsilon=1e-6;tangent=(retract(scene,state,update*epsilon)-retract(scene,state,-update*epsilon))/(2*epsilon)
    tangent_error=float((tangent-velocity).abs().max());assert tangent_error<1e-8
    arbitrary=.2*torch.randn_like(update)*fixed[None,:,None];arbitrary.requires_grad_(True)
    weight=torch.randn_like(x);direction=torch.randn_like(update)*fixed[None,:,None]
    scalar=(retract(scene,state,arbitrary)*weight).sum();gradient=torch.autograd.grad(scalar,arbitrary)[0]
    fd=((retract(scene,state,arbitrary+epsilon*direction)-retract(scene,state,arbitrary-epsilon*direction))*weight).sum()/(2*epsilon)
    derivative_error=float((fd-(gradient*direction).sum()).abs());assert derivative_error<1e-8,derivative_error
    full,states=load_sample(ROOT/'.local/coupling_v3/data/mixed_08.npz')
    full.use_collective_retraction=True;start=select(states,slice(0,1))
    proposal=torch.zeros(1,full.n,6,device=device)
    mask=full.kind==1;proposal[:,mask,:3]=.8*torch.randn(1,int(mask.sum()),3,device=device);proposal=proposal*full.dof
    # Coupled cloth belongs to a cloth-body component and correctly keeps its
    # existing guarded path; also test a real independent all-cloth component.
    independent,seq=load_sample(ROOT/'.local/mixed_response_v1/data/mixed_08.npz')
    independent.use_collective_retraction=True;start=select(seq,slice(0,1));proposal=torch.randn(1,independent.n,6,device=device)*.5*independent.dof
    scale,valid=geometry_scale(independent,start,proposal)
    clearance=float('inf')
    for alpha in torch.linspace(0,1,101):
        candidate=apply_update(independent,start,proposal,scale*alpha)
        sites=candidate.x[:,independent.site_owner]+so3.rotate(candidate.q[:,independent.site_owner],independent.site_local)
        clearance=min(clearance,float((sites[...,2]-independent.site_radius-independent.plane_height).min()))
    assert bool(valid.all()) and clearance>=-1e-7,(valid,clearance)
    parameter=torch.nn.Parameter(torch.zeros(2,device=device));parameter.grad=torch.tensor([1e30,2e30],device=device)
    fp32_overflow=not bool(torch.isfinite(parameter.grad.norm()))
    norm=clip_gradient_norm_fp64([parameter],1.)
    assert fp32_overflow and bool(torch.isfinite(norm)) and abs(float(parameter.grad.norm())-1)<1e-6
    parameter.grad[0]=float('nan')
    try:clip_gradient_norm_fp64([parameter],1.)
    except RuntimeError:pass
    else:raise AssertionError('A real NaN gradient was accepted')
    report={'status':'PASS','finite_rigid_rotation_error':rotation_error,'edge_distance_error':distance_error,'zero_update_bit_exact':True,'proposal_tangent_error':tangent_error,'retraction_backward_FD_error':derivative_error,'sampled_guarded_curve_minimum_plane_clearance':clearance,'finite_fp32_gradient_norm_can_overflow':fp32_overflow,'fp64_norm_clips_finite_gradients':True,'actual_nan_gradients_still_rejected':True,'scope':'Geometric SE3 retraction of isolated cloth components; coupled and tet paths remain separately guarded.'}
    path=ROOT/'reports/official_demos/retraction_verification.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
