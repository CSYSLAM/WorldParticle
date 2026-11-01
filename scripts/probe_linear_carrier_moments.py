"""Unintegrated CPU probe: positive polynomial carrier attention in O(NF)."""
from collections import Counter
import hashlib
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path
import time

import torch

ROOT=Path(__file__).resolve().parents[1]


def features(value,degree=4):
    if degree<0 or degree%2:raise ValueError('An even degree is required for pointwise positivity')
    columns=[torch.ones_like(value[...,:1])]
    for order in range(1,degree+1):
        indices=list(combinations_with_replacement(range(value.shape[-1]),order))
        scale=value.new_tensor([1/math.sqrt(math.prod(math.factorial(count) for count in Counter(row).values())) for row in indices])
        ids=torch.tensor(indices,device=value.device)
        columns.append(value[...,ids].prod(-1)*scale)
    return torch.cat(columns,-1)


def polynomial(dot,degree=4):
    out=torch.ones_like(dot);term=torch.ones_like(dot)
    for order in range(1,degree+1):term=term*dot/order;out=out+term
    return out


def pooled(query,key,position,carrier):
    # position is a centered dimensionless polar vector; query/key are
    # invariant latent scalars. Their concatenation uses a complete tensor
    # polynomial, so arbitrary spatial basis axes do not enter the kernel.
    q=features(torch.cat((query,position),-1));k=features(torch.cat((key,position),-1))
    denominator=q@k.sum(0)
    if not bool((denominator>0).all()):raise ValueError('Nonpositive numerical denominator; input scaling needs review')
    return (q@(k.T@carrier))/denominator[:,None]


def tensor_pooled(query,key,position,carrier):
    """Dimensionless polar/axial fields: base, dd^T, and cross-coupling.

    The caller must divide displacement carriers by its physical length
    before entering this prototype and restore it for polar outputs.
    These fields are proposed port directions, never direct pose updates.
    """
    x=position;u,a=carrier.split(3,-1)
    du=(x*u).sum(-1,keepdim=True);da=(x*a).sum(-1,keepdim=True)
    moments=torch.cat((carrier,torch.linalg.cross(x,u),torch.linalg.cross(x,a),du,da,
        (x[:,:,None]*u[:,None,:]).flatten(1),(x[:,:,None]*a[:,None,:]).flatten(1),x*du,x*da),-1)
    result=pooled(query,key,x,moments);base=result[:,:6];bu,ba=base.split(3,-1)
    longitudinal_u=x*(x*bu).sum(-1,keepdim=True)-x*result[:,12:13]-(result[:,14:23].reshape(-1,3,3)@x[:,:,None])[...,0]+result[:,32:35]
    longitudinal_a=x*(x*ba).sum(-1,keepdim=True)-x*result[:,13:14]-(result[:,23:32].reshape(-1,3,3)@x[:,:,None])[...,0]+result[:,35:38]
    cross_u=torch.linalg.cross(x,ba)-result[:,9:12]
    cross_a=torch.linalg.cross(x,bu)-result[:,6:9]
    return base,torch.cat((longitudinal_u,longitudinal_a),-1),torch.cat((cross_u,cross_a),-1)


def tensor_checks(q,k,x,v,weights):
    fields=tensor_pooled(q,k,x,v);delta=x[:,None]-x[None]
    long=delta[...,None,:]*(delta[...,None,:]*v.reshape(1,len(v),2,3)).sum(-1,keepdim=True)
    cross=torch.cat((torch.linalg.cross(delta,v[None,:,3:].expand_as(delta)),torch.linalg.cross(delta,v[None,:,:3].expand_as(delta))),-1)
    oracle=[(weights[...,None]*long.flatten(-2)).sum(1)/weights.sum(-1,keepdim=True),(weights[...,None]*cross).sum(1)/weights.sum(-1,keepdim=True)]
    error=max(float((a-b).abs().max()) for a,b in zip(fields[1:],oracle));assert error<2e-12
    errors=[]
    for sign in (1.,-1.):
        rotation,_=torch.linalg.qr(torch.randn(3,3,dtype=x.dtype));rotation[:,0]*=sign*torch.linalg.det(rotation)
        value=torch.cat((v[:,:3]@rotation.T,sign*v[:,3:]@rotation.T),-1)
        moved=tensor_pooled(q,k,x@rotation.T,value)
        expected=[torch.cat((field[:,:3]@rotation.T,sign*field[:,3:]@rotation.T),-1) for field in fields]
        difference=max(float((a-b).abs().max()) for a,b in zip(moved,expected));assert difference<2e-12
        errors.append(difference)
    # One x-directed source: the remote diagonal point needs a y component.
    position=x.new_tensor([[0.,0.,0.],[1.,1.,0.],[-1.,-1.,0.]])
    source=v.new_zeros(3,6);source[0,0]=1;zeros=q.new_zeros(3,8)
    base,longitudinal,mixed=tensor_pooled(zeros,zeros,position,source)
    assert float(base[1,1])==0 and float(longitudinal[1,1])>0 and float(mixed[1,5])!=0
    return {'dense_tensor_oracle_error':error,'proper_rotation_error':errors[0],'polar_axial_reflection_error':errors[1],'new_remote_direction_y':float(longitudinal[1,1]),'force_to_rotation_cross_direction_z':float(mixed[1,5]),'scalar_transport_remote_y':float(base[1,1]),'dimensionless_input_protocol':True}


def main():
    torch.set_num_threads(2);torch.manual_seed(1907);dtype=torch.float64;n=96
    q=torch.randn(n,8,dtype=dtype)*.12;k=torch.randn_like(q)*.12;x=torch.randn(n,3,dtype=dtype)*.2;x=x-x.mean(0)
    v=torch.randn(n,6,dtype=dtype);zq=torch.cat((q,x),-1);zk=torch.cat((k,x),-1)
    weights=polynomial(zq@zk.T);assert bool((weights>0).all())
    exact=weights@v/weights.sum(-1,keepdim=True);actual=pooled(q,k,x,v)
    error=float((actual-exact).abs().max());assert error<2e-12
    tensor_result=tensor_checks(q,k,x,v,weights)
    rotation,_=torch.linalg.qr(torch.randn(3,3,dtype=dtype));rotation[:,0]*=torch.linalg.det(rotation)
    transformed=torch.cat((v[:,:3]@rotation.T,v[:,3:]@rotation.T),-1)
    moved=pooled(q,k,x@rotation.T,transformed)
    expected=torch.cat((actual[:,:3]@rotation.T,actual[:,3:]@rotation.T),-1)
    rotation_error=float((moved-expected).abs().max());assert rotation_error<2e-12
    order=torch.randperm(n);permutation_error=float((pooled(q[order],k[order],x[order],v[order])-actual[order]).abs().max());assert permutation_error<2e-12
    theta=torch.arange(128,dtype=dtype)*2*math.pi/128
    ring=torch.stack((theta.cos(),theta.sin(),theta*0),-1);zero=torch.zeros(128,8,dtype=dtype)
    load=torch.stack(((3*theta).cos(),(3*theta).sin(),theta*0),-1);load=torch.cat((load,load*0),-1)
    assert float(load.sum(0).norm())<1e-12
    carried=pooled(zero,zero,ring,load);ratio=float(carried.norm()/load.norm());correlation=float((carried*load).sum()/(carried.norm()*load.norm()))
    assert ratio>.01 and correlation>1-1e-12
    remote=torch.zeros_like(v);remote[0,0]=1;remote[-1,0]=-1
    reached=pooled(q,k,x,remote);assert bool((reached[1:-1,:3].norm(dim=-1)>0).any())
    positive_grid=polynomial(torch.linspace(-100,100,20001,dtype=dtype));assert bool((positive_grid>0).all())
    begin=time.perf_counter();large=pooled(q.repeat(32,1),k.repeat(32,1),x.repeat(32,1),v.repeat(32,1));seconds=time.perf_counter()-begin
    assert torch.isfinite(large).all()
    report={'status':'UNINTEGRATED_COMPONENT_PROTOTYPE_PASS','new_optimizer_updates':0,'gpu_used':False,'degree':4,'content_dimensions':8,'spatial_dimensions':3,'moment_feature_count':features(zq[:1]).shape[-1],'dense_polynomial_oracle_error':error,'proper_rotation_error':rotation_error,'permutation_error':permutation_error,'zero_net_ring_harmonic3_amplitude_ratio':ratio,'zero_net_ring_harmonic3_correlation':correlation,'remote_initial_zero_nodes_reached':True,'pointwise_polynomial_minimum_on_sample_grid':float(positive_grid.min()),'large_probe':{'nodes':len(large),'cpu_seconds':seconds,'pair_matrix_allocated':False},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Only this bounded-input CPU mathematical prototype. An even Taylor polynomial is positive on the real line, and its complete tensor expansion gives linear-in-N aggregation at fixed degree/content width. It is a different kernel from deployed softmax/Gaussian transport, requires new training and numerical/physics/runtime validation, and is not a measured GPU speedup or a universal inverse-capacity proof. Large magnitude cancellation, adaptive bandwidth, near-field detail and higher harmonics remain untested.'}
    report['tensor_carrier_fields']=tensor_result
    path=ROOT/'reports/shared_hierarchy_v20/linear_carrier_probe.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
