"""Check the learned gap guard's zero, geometry and gradient contracts."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import torch
    from types import SimpleNamespace as NS
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.soft_surface_ports import SoftSurfacePorts
    from wp_vbd.surface_gap_guard import guard
    from wp_vbd.data import State
    dtype=torch.float64
    ports=PointPorts(torch.tensor([[0,1]]),torch.eye(2,dtype=dtype)[None],torch.tensor([[True,False]]),
        torch.zeros(1,2,3,dtype=dtype),torch.tensor([True,False,True]))
    soft=SoftSurfacePorts(ports,torch.tensor([0]),torch.tensor([0]),torch.tensor([[1,-1,-1]]),torch.tensor([1]),
        torch.tensor([-1]),torch.tensor([[0.,0.,1.]],dtype=dtype),torch.tensor([.002],dtype=dtype),
        torch.zeros(1,dtype=dtype),torch.zeros(1,3,dtype=dtype))
    scene=NS(n=3,kind=torch.tensor([2,1,2]),candidates=NS(soft=soft),body_com=torch.zeros(3,3,dtype=dtype))
    x=torch.zeros(1,3,3,dtype=dtype);q=torch.zeros(1,3,4,dtype=dtype);q[...,3]=1
    x[:,1,2]=.0015  # Positive contact depth, below the guard tolerance.
    state=State(x,q,torch.zeros_like(x),torch.zeros_like(x));_,jac,depth=soft.geometry(state,scene.body_com)
    contact=dict(soft_rows=dict(jacobian=jac,raw_depth=depth,force_eligible=torch.ones(1,1,dtype=torch.bool)))
    inverse=torch.eye(6,dtype=dtype)[None,None].expand(1,3,-1,-1).clone();inverse[:,1]*=2;inverse[:,2]=0
    base=x.new_zeros(1,3,2,6);zero=base.clone()
    value,_=guard(scene,base,zero,contact,inverse);assert torch.equal(value,zero)
    proposed=zero.clone();proposed[:,1,:,0]=.001;proposed[:,1,:,2]=-.01
    value,_=guard(scene,base,proposed,contact,inverse)
    relative=value[:,1]-value[:,0]
    assert relative[...,2].min()>=-.0015-1e-14
    assert torch.equal(value[...,0],proposed[...,0]),'No tangent friction or weld belongs in this guard'
    change=value-proposed
    torch.testing.assert_close(change[:,0]+.5*change[:,1],torch.zeros_like(change[:,0]),rtol=0,atol=1e-14)
    opening=zero.clone();opening[:,1,:,2]=.01
    free,_=guard(scene,base,opening,contact,inverse);assert torch.equal(free,opening)
    baseline=base.clone().requires_grad_()
    bounded,_=guard(scene,baseline,proposed,contact,inverse)
    final=baseline+bounded
    normal_relative=(final[:,1,0,2]-final[:,0,0,2]).sum()
    baseline_gradient=torch.autograd.grad(normal_relative,baseline)[0]
    assert baseline_gradient.abs().max()<1e-12,'Guard must differentiate its learned baseline gap'
    rotation=x.new_tensor([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    soft.normal=soft.normal@rotation.T
    rotated=proposed.clone();rotated[...,:3]=rotated[...,:3]@rotation.T
    result,_=guard(scene,base,rotated,contact,inverse)
    torch.testing.assert_close(result[...,:3],value[...,:3]@rotation.T,atol=1e-14,rtol=0)
    soft.normal=soft.normal@rotation
    contact['soft_rows']['raw_depth']=depth+.004
    unchanged,_=guard(scene,base,zero,contact,inverse);assert torch.equal(unchanged,zero)
    leaf=zero.clone().requires_grad_();live,_=guard(scene,base,leaf,contact,inverse)
    live[:,1,:,0].sum().backward();assert torch.isfinite(leaf.grad).all() and leaf.grad.norm()>0
    report=dict(status='PASS',zero_bit_identical=True,additional_penetration_bounded=True,
        tangent_and_opening_unchanged=True,weighted_equal_opposite_redistribution=True,
        rotation_equivariant=True,preexisting_penetration_zero_unchanged=True,live_gradients=True,
        baseline_gap_derivative_correct=True,
        scope='Single-contact exact geometry and gradient contract; real multi-contact autonomous verification still required')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(report)


if __name__=='__main__':main()
