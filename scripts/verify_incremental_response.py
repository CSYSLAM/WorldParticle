"""Check v36 moving fixed points, time order and rotation covariance."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
    import torch
    from wp_vbd.force_features import incremental_basis,physical_displacement
    from wp_vbd import math3d as so3
    torch.manual_seed(36);dtype=torch.float64
    p=torch.zeros(2,9,6,3,dtype=dtype);a=torch.zeros_like(p)
    p[...,1,:]=torch.randn(2,9,3,dtype=dtype);p[...,2,:]=p[...,1,:]
    p[...,3:5,:]=torch.randn(2,9,2,3,dtype=dtype)
    new=incremental_basis(p,a)
    assert all(torch.count_nonzero(v)==0 for v in new),'Uniform translation must have zero correction in every direction'
    p=torch.randn_like(p)*.01;a=torch.randn_like(a)*.01
    u,v=incremental_basis(p,a)
    boost=torch.randn(2,9,3,dtype=dtype)*.1
    shifted=p.clone();shifted[...,1,:]+=boost;shifted[...,2,:]+=boost
    u2,v2=incremental_basis(shifted,a)
    assert torch.allclose(u,u2,atol=1e-15) and torch.allclose(v,v2,atol=1e-15)
    rotation=so3.matrix(so3.normalize(torch.randn(4,dtype=dtype)))
    rotate=lambda x:torch.einsum('ij,...j->...i',rotation,x)
    u2,v2=incremental_basis(rotate(p),rotate(a))
    assert torch.allclose(u2,rotate(u),atol=1e-15) and torch.allclose(v2,rotate(v),atol=1e-15)
    # Constant acceleration, no strain rate: halve h => quarter the leading
    # output directions. Geometry excitation is bounded and asymptotically h².
    def interval(h):
        p=torch.zeros(1,1,6,3,dtype=dtype);a=torch.zeros_like(p)
        p[...,1,0]=.3*h+.5*2*h*h;p[...,2,0]=.3*h
        p[...,0,0]=.4*h*h;p[...,3,1]=.1;p[...,4,2]=9.81*h*h
        return incremental_basis(p,a)[0]
    large,small=interval(.01),interval(.005)
    assert torch.allclose(small[...,:3,:],large[...,:3,:]/4,atol=1e-16)
    coefficients=torch.randn_like(u[...,0],requires_grad=True)
    loss=((coefficients[...,None]*u).sum(-2).square().sum())
    loss.backward();assert torch.isfinite(coefficients.grad).all() and coefficients.grad.norm()>0
    from types import SimpleNamespace as NS
    from wp_vbd.data import State
    com=torch.tensor([[.1,.2,.3]],dtype=dtype)
    q0=torch.tensor([[[0.,0.,0.,1.]]],dtype=dtype)
    q1=so3.normalize(torch.tensor([[[.1,.2,.05,1.]]],dtype=dtype))
    drift=torch.tensor([[[.001,.002,0.]]],dtype=dtype)
    start=State(-so3.rotate(q0,com),q0,drift,drift)
    end=State(drift-so3.rotate(q1,com),q1,drift,drift)
    scene=NS(metadata={'contract':'rod_shape_contact_com_v40'},body_com=com)
    assert torch.allclose(physical_displacement(scene,end,start),drift,atol=1e-15)
    report=dict(status='PASS',uniform_translation_zero=True,bulk_velocity_removed=True,
        rotation_covariant=True,acceleration_directions_scale_h_squared=True,finite_nonzero_gradients=True,
        rotating_offset_com_uses_physical_displacement=True,
        scope='Direction contract only; task-level frozen validation required')
    out=ROOT/'outputs/direct_v36';out.mkdir(exist_ok=True)
    (out/'basis_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
