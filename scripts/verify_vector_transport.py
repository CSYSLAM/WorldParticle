"""Nonlocal direction capacity, exact initialization, frames and gradients."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch
from wp_vbd import math3d as so3
from wp_vbd.data import State
from wp_vbd.hierarchical_response import HierarchicalVectorResponse
from wp_vbd.vector_transport import InvariantVectorTransport
from verify_protected_response import fixture


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',default='cpu');parser.add_argument('--report',type=Path,default=ROOT/'reports/shared_hierarchy_v20/vector_transport_cpu.json');args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(413);torch.use_deterministic_algorithms(True)
    scene,state,_,_,relation,_,_=fixture()
    if args.device!='cpu':
        for key,value in vars(scene).copy().items():
            if isinstance(value,torch.Tensor):setattr(scene,key,value.to(args.device))
        scene.interaction_entities=[ids.to(args.device) for ids in scene.interaction_entities]
        for key,value in vars(scene.layout).copy().items():
            if isinstance(value,torch.Tensor):setattr(scene.layout,key,value.to(args.device))
        scene.layout.slots=[(rows.to(args.device),ids.to(args.device)) for rows,ids in scene.layout.slots]
        scene.device=torch.device(args.device)
        state=State(*(value.to(args.device) for value in (state.x,state.q,state.v,state.omega)))
        relation=relation.to(args.device)
    state.v.zero_();state.omega.zero_()
    model=HierarchicalVectorResponse().to(device=args.device,dtype=state.x.dtype)
    h=torch.randn(1,scene.n,32,device=state.x.device,dtype=state.x.dtype)
    source=torch.zeros(1,scene.n,6,device=state.x.device,dtype=state.x.dtype);source[:,1,0]=1.;source[:,2,3:]=source.new_tensor([.3,-.2,.1])
    old=model.ports(scene,state,source,h,relation,.01);raw=model.make_ports(scene,state,source,h,relation,.01)
    assert torch.equal(old,raw)
    raw.sum().backward();gradient=float(model.transport.gain.weight.grad.norm());assert gradient>0
    with torch.no_grad():model.transport.gain.bias.fill_(.2)
    nonlocal_ports=model.make_ports(scene,state,source,h,relation,.01)
    assert torch.count_nonzero(old[:,5])==0 and float(nonlocal_ports[:,5].norm())>1e-6
    transform=so3.matrix(so3.exp(source.new_tensor([.4,-.2,.7])));six=torch.block_diag(transform,transform)
    moved=SimpleNamespace(**scene.__dict__)
    moved.rest_x=scene.rest_x@transform.T+source.new_tensor([2.,-1.,.3]);qr=so3.exp(source.new_tensor([.4,-.2,.7]));moved.rest_q=so3.multiply(qr,scene.rest_q)
    ss=State(state.x@transform.T+source.new_tensor([2.,-1.,.3]),so3.multiply(qr,state.q),state.v@transform.T,state.omega@transform.T)
    rotated=model.make_ports(moved,ss,source@six.T,h,relation,.01)
    expected=torch.einsum('ij,bnjc->bnic',six,nonlocal_ports)
    covariance=float((rotated-expected).abs().max());assert covariance<1e-9,covariance
    scaled=SimpleNamespace(**scene.__dict__);scaled.length=scene.length*100;scaled.body_com=scene.body_com*100;scaled.rest_x=scene.rest_x*100
    sp=source.clone();sp[...,:3]*=100
    scaled_ports=model.make_ports(scaled,State(state.x*100,state.q,state.v*100,state.omega),sp,h,relation,.01)
    wanted=nonlocal_ports.clone();wanted[...,:3,:]*=100
    units=float((scaled_ports-wanted).abs().max());assert units<1e-9,units
    changed=source.clone();changed[:,6:]=float('nan');hh=h.clone();hh[:,6:]=float('nan')
    isolated=model.make_ports(scene,state,changed,hh,relation,.01)
    assert torch.equal(isolated[:,:6],nonlocal_ports[:,:6])
    n=32;angle=torch.arange(n,device=source.device,dtype=source.dtype)*(2*torch.pi/n)
    positions=torch.stack((angle.cos(),angle.sin(),torch.zeros_like(angle)),-1)
    ring=SimpleNamespace(n=n,length=1.,movable=torch.ones(n,device=source.device,dtype=torch.bool),interaction_entities=[torch.arange(n,device=source.device)],metadata={})
    q=source.new_zeros(1,n,4);q[...,3]=1
    carrier=source.new_zeros(1,n,6);carrier[0,:,2]=(3*angle).sin()
    transport=InvariantVectorTransport().to(device=args.device,dtype=source.dtype)
    out,_=transport(ring,State(positions[None],q,source.new_zeros(1,n,3),source.new_zeros(1,n,3)),carrier,source.new_zeros(1,n,32))
    balanced=float(carrier.sum(1).abs().max());amplitude=float(out.norm());assert balanced<1e-12 and amplitude>1e-3
    correlation=float((out[...,2]*carrier[...,2]).sum()/(out[...,2].norm()*carrier[...,2].norm()));assert correlation>1-1e-9
    result={'status':'PASS','device':args.device,'transport_parameters':sum(p.numel() for p in transport.parameters()),'zero_gain_ports_bitexact':True,'initial_gain_gradient_norm':gradient,'remote_node_with_zero_local_carriers_receives_direction':float(nonlocal_ports[:,5].norm()),'rotation_translation_covariance_error':covariance,'length_unit_scale_error':units,'other_component_nan_does_not_relay':True,'balanced_ring_harmonic3':{'net_source':balanced,'transport_norm':amplitude,'phase_correlation':correlation},'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('vector_transport.py','hierarchical_response.py','vector_response.py')},'scope':'Direction capacity and encoding invariance. Physical projection/inverse, full dynamics, contact lifecycle and performance are checked separately.'}
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
