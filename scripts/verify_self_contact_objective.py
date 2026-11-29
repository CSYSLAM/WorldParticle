"""Verify teacher-relative clearance supervision without Newton or CUDA."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.modules['newton']=None;sys.modules['warp']=None
import torch
from wp_vbd import math3d
from wp_vbd.data import State
from wp_vbd.self_contact_objective import clearance_loss


def state(x):
    x=x[None] if x.ndim==2 else x
    q=torch.zeros(*x.shape[:2],4,dtype=x.dtype);q[...,3]=1
    return State(x,q,torch.zeros_like(x),torch.zeros_like(x))


def check(kind,rest):
    scene=SimpleNamespace(length=1.,rest_x=rest,layout=SimpleNamespace(
        incidence=torch.tensor([[0,1,2,3]]),relation_kind=torch.tensor([kind])))
    reference=state(rest)
    expected=rest.clone();expected[3 if kind==9 else 2:,2]=.01
    target=state(expected)
    bad=expected.clone();bad[3 if kind==9 else 2:,2]=-.005;bad.requires_grad_(True)
    zero,_=clearance_loss(scene,target,target,reference)
    value,_=clearance_loss(scene,state(bad),target,reference)
    assert float(zero)==0 and value>0
    value.backward();assert torch.isfinite(bad.grad).all()
    assert bool((bad.grad[3 if kind==9 else 2:,2]<0).all())
    corrected=state(bad.detach()-1e-8*bad.grad)
    smaller,_=clearance_loss(scene,corrected,target,reference);assert smaller<value
    rotation=math3d.exp(torch.tensor([.21,-.32,.17],dtype=torch.float64))
    offset=torch.tensor([2.,-1.,.4],dtype=torch.float64)
    transform=lambda s:state(math3d.rotate(rotation,s.x)+offset)
    transformed=SimpleNamespace(length=1.,rest_x=math3d.rotate(rotation,rest)+offset,layout=scene.layout)
    rotated,_=clearance_loss(transformed,transform(state(bad.detach())),transform(target),transform(reference))
    assert torch.allclose(value,rotated,rtol=1e-10,atol=1e-10)
    translated,_=clearance_loss(scene,state(bad.detach()+offset),target,reference)
    assert torch.allclose(value,translated,rtol=1e-10,atol=1e-10)
    scene.layout.relation_kind.fill_(0)
    empty,_=clearance_loss(scene,state(bad.detach()),target,reference);assert float(empty)==0


if __name__=='__main__':
    torch.set_num_threads(1)
    check(9,torch.tensor([[0.,0,0],[1,0,0],[0,1,0],[.2,.2,.1]],dtype=torch.float64))
    check(10,torch.tensor([[-.5,0,0],[.5,0,0],[0,-.5,.1],[0,.5,.1]],dtype=torch.float64))
    print('PASS: VF/EE teacher zero, finite corrective gradients, rigid-coordinate invariance, common-motion preservation, empty rows')
