"""Check weighted-port response accuracy, reciprocity, covariance and gradients."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.material_contact_ports import block_projection
    torch.set_num_threads(1);torch.manual_seed(42)
    dtype=torch.float64
    owners=torch.tensor([[0,1,2,3],[0,1,2,3]])
    jac=torch.zeros(1,2,4,3,6,dtype=dtype);eye=torch.eye(3,dtype=dtype)
    jac[:,:,0,:,:3]=-eye
    weights=torch.tensor([[.8,.15,.05],[.1,.3,.6]],dtype=dtype)
    jac[:,:,1:,:,:3]=weights[None,:,:,None,None]*eye
    masses=torch.tensor([2.,.03,.04,.05],dtype=dtype)
    inverse=torch.zeros(1,4,6,6,dtype=dtype);inverse[:,:,:3,:3]=eye/masses[None,:,None,None]
    inverse[:,0,3:,3:]=eye
    rhs=torch.randn(1,2,2,3,dtype=dtype,requires_grad=True)
    correction=block_projection(owners,jac,inverse,rhs)
    achieved=torch.einsum('brsci,brski->brkc',jac,correction[:,owners])
    relative_error=float((achieved+rhs).norm()/rhs.norm())
    assert relative_error<1e-4
    momentum=(correction[...,:3]*masses[None,:,None,None]).sum(1)
    assert momentum.abs().max()<1e-12
    loss=correction.square().sum();gradient=torch.autograd.grad(loss,rhs)[0]
    eps=1e-6;delta=torch.zeros_like(rhs);delta[0,0,0,0]=eps
    finite=(block_projection(owners,jac,inverse,rhs.detach()+delta).square().sum()-
            block_projection(owners,jac,inverse,rhs.detach()-delta).square().sum())/(2*eps)
    gradient_error=float((gradient[0,0,0,0]-finite).abs())
    assert gradient_error<1e-6
    angle=torch.tensor(.71,dtype=dtype);c=angle.cos();s=angle.sin()
    rotation=torch.stack((torch.stack((c,-s,c*0)),torch.stack((s,c,c*0)),torch.tensor([0.,0.,1.],dtype=dtype)))
    six=torch.block_diag(rotation,rotation)
    rotated_jac=rotation@jac@six.T
    rotated_inverse=six@inverse@six.T
    rotated_rhs=rhs.detach()@rotation.T
    rotated=block_projection(owners,rotated_jac,rotated_inverse,rotated_rhs)
    covariance_error=float((rotated-correction.detach()@six.T).abs().max())
    assert covariance_error<1e-11
    # Two independent tangent constraints, with no spurious normal lock.
    basis=eye[:2];tangent_jac=torch.einsum('cd,brsdi->brsci',basis,jac)
    tangent_rhs=rhs.detach()[...,:2].clone().requires_grad_()
    tangent=block_projection(owners,tangent_jac,inverse,tangent_rhs)
    achieved=torch.einsum('brsci,brski->brkc',tangent_jac,tangent[:,owners])
    tangent_error=float((achieved+tangent_rhs).norm()/tangent_rhs.norm())
    assert tangent_error<1e-4
    tangent_momentum=float((tangent[...,:3]*masses[None,:,None,None]).sum(1).abs().max())
    assert tangent_momentum<1e-12
    tangent_gradient=torch.autograd.grad(tangent.square().sum(),tangent_rhs)[0]
    perturb=torch.zeros_like(tangent_rhs);perturb[0,0,0,0]=eps
    tangent_finite=(block_projection(owners,tangent_jac,inverse,tangent_rhs.detach()+perturb).square().sum()-
        block_projection(owners,tangent_jac,inverse,tangent_rhs.detach()-perturb).square().sum())/(2*eps)
    tangent_gradient_error=float((tangent_gradient[0,0,0,0]-tangent_finite).abs())
    assert tangent_gradient_error<1e-6
    rotated_basis=basis@rotation.T
    rotated_tangent_jac=rotated_basis[None,None,None]@rotated_jac
    rotated_tangent=block_projection(owners,rotated_tangent_jac,rotated_inverse,tangent_rhs.detach())
    tangent_covariance=float((rotated_tangent-tangent.detach()@six.T).abs().max())
    assert tangent_covariance<1e-11
    compliance=torch.zeros(1,2,3,3,dtype=dtype);compliance[:,:,2,2]=torch.tensor([.3,2.],dtype=dtype)
    soft,multiplier=block_projection(owners,jac,inverse,rhs.detach(),regularization=0.,
        return_multiplier=True,row_compliance=compliance)
    residual=torch.einsum('brsci,brski->brkc',jac,soft[:,owners])+rhs.detach()
    spring_error=float((residual-torch.einsum('brcd,brkd->brkc',compliance,multiplier)).abs().max())
    assert spring_error<1e-12
    soft_rotated=block_projection(owners,rotated_jac,rotated_inverse,rotated_rhs,regularization=0.,
        row_compliance=rotation@compliance@rotation.T)
    soft_covariance=float((soft_rotated-soft@six.T).abs().max())
    assert soft_covariance<1e-11
    report=dict(status='PASS',relative_contact_residual=relative_error,
        reciprocal_linear_momentum_error=float(momentum.abs().max()),
        finite_difference_gradient_error=gradient_error,rotation_covariance_error=covariance_error,
        tangent_2d=dict(relative_contact_residual=tangent_error,linear_momentum_error=tangent_momentum,
            finite_difference_gradient_error=tangent_gradient_error,rotation_covariance_error=tangent_covariance),
        finite_contact_compliance=dict(spring_residual_error=spring_error,rotation_covariance_error=soft_covariance),
        native_calls=0,iterations=0,linear_solves=1,
        scope='One fixed-contact block projection; full tasks and normal/penetration checks remain required')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
