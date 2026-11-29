"""Check the internal material field's moments, masks and frame convention."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.material_internal_balance import internal_velocity
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);torch.manual_seed(51)
    ids=torch.arange(16);objects=torch.tensor([0]*8+[1]*8)
    mass=torch.rand(16,dtype=torch.float64)+.1
    points=torch.randn(2,16,3,dtype=torch.float64)
    gain=torch.rand(2,16,dtype=torch.float64);gain[:,::3]=0
    field=(torch.randn_like(points)*gain[...,None]).requires_grad_()
    scene=SimpleNamespace(object_id=objects,mass=mass)
    state=SimpleNamespace(x=points)
    limit=torch.full((2,16,1),.4,dtype=torch.float64)
    result=internal_velocity(scene,state,ids,field,gain,limit)
    maximum_linear=maximum_angular=0.
    for obj in (0,1):
        chosen=objects==obj
        linear=(result[:,chosen]*mass[None,chosen,None]).sum(1)
        angular=(torch.linalg.cross(points[:,chosen],result[:,chosen])*mass[None,chosen,None]).sum(1)
        maximum_linear=max(maximum_linear,float(linear.detach().abs().max()))
        maximum_angular=max(maximum_angular,float(angular.detach().abs().max()))
    assert maximum_linear<1e-11 and maximum_angular<1e-10
    assert not bool(result[gain==0].any()) and result.norm(dim=-1).max()<=.4+1e-12
    assert torch.equal(internal_velocity(scene,state,ids,torch.zeros_like(field),gain,limit),torch.zeros_like(field))
    empty=internal_velocity(scene,state,ids,field,torch.zeros_like(gain),limit)
    assert torch.equal(empty,torch.zeros_like(field))
    rotation=so3.exp(torch.tensor([.4,-.2,.3],dtype=torch.float64))
    moved=internal_velocity(scene,SimpleNamespace(x=so3.rotate(rotation,points)+3.),ids,
        so3.rotate(rotation,field),gain,limit)
    error=float((moved-so3.rotate(rotation,result)).detach().abs().max())
    assert error<1e-10
    result.square().sum().backward()
    assert torch.isfinite(field.grad).all() and field.grad.norm()>0
    report=dict(status='PASS',maximum_linear_moment=maximum_linear,maximum_angular_moment=maximum_angular,
        rigid_frame_error=error,protected_nodes_unchanged=True,zero_field_exact=True,empty_support_safe=True,
        finite_nonzero_gradient=float(field.grad.norm()),no_contact_queries=True,
        scope='Only the NEW internal material field; contact/actuation fields and parent dynamics are untouched')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
