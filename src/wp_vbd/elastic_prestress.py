"""Positive geometric stiffness for linear particle paths under prestress.

For the existing stable Neo-Hookean energy, the second Piola stress is
S=mu I + ((mu+lambda)(J-1)-mu) J (F^T F)^-1. Its positive spectral part
adds sum_i dF_i S_+ dF_i^T to the frozen positive material metric. It vanishes
at stress-free rest; it need not annihilate rotations along a LINEAR path
when the material is prestressed. No force or constitutive energy changes.
"""
import torch

from . import math3d as so3


def second_piola(f, material):
    dimension = f.shape[-1]
    mu = material[:, 0]
    lam = material[:, :2].sum(-1)
    inverse = torch.linalg.inv_ex(f.transpose(-1, -2) @ f, check_errors=False)
    jacobian = torch.linalg.det(f) if dimension == 3 else torch.linalg.cross(f[..., 0], f[..., 1]).norm(dim=-1)
    if bool((inverse.info != 0).any() | (jacobian <= 0).any()) or not bool(torch.isfinite(inverse.inverse).all()):
        raise ValueError('Prestress needs nonsingular, positively oriented material geometry')
    pressure = lam * (jacobian - 1) - mu
    stress = mu[:, None, None] * torch.eye(dimension, device=f.device, dtype=f.dtype)
    stress = stress + (pressure * jacobian)[..., None, None] * inverse.inverse
    if not bool(torch.isfinite(stress).all()):
        raise ValueError('Nonfinite second Piola stress')
    return (stress + stress.transpose(-1, -2)) / 2


class PositiveStress(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        spectrum, frame = so3.eigh_zero_safe(value)
        positive = spectrum.clamp_min(0)
        ctx.save_for_backward(spectrum, frame, positive)
        return (frame * positive[..., None, :]) @ frame.transpose(-1, -2)

    @staticmethod
    def backward(ctx, gradient):
        spectrum, frame, positive = ctx.saved_tensors
        spread = spectrum[..., :, None] - spectrum[..., None, :]
        equal = spread == 0
        divided = (positive[..., :, None] - positive[..., None, :]) / torch.where(equal, 1., spread)
        slope = (spectrum.sign() + 1.) / 2.
        divided = torch.where(equal, slope[..., :, None], divided)
        coordinates = frame.transpose(-1, -2) @ gradient @ frame
        back = frame @ (divided * coordinates) @ frame.transpose(-1, -2)
        return (back + back.transpose(-1, -2)) / 2


def positive_prestress_diagonal(f, dm, material, measure):
    """Position derivative of the same positive stress used in factorization."""
    active = torch.where(material[:, :2].sum(-1) > 0)[0]
    shape = torch.cat((-dm.sum(-2, keepdim=True), dm), -2)
    result = f.new_zeros(len(f), len(dm), dm.shape[-1] + 1)
    if not len(active):
        return result
    stress = PositiveStress.apply(second_piola(f[:, active], material[active]))
    gradient = shape[active]
    diagonal = torch.einsum('rsa,brac,rsc->brs', gradient, stress, gradient) * measure[active, None]
    return result.index_copy(1, active, diagonal)


@torch.no_grad()
def positive_prestress_factor(f,dm,material,measure):
    batch,rows,spatial,dimension=f.shape
    if spatial!=3 or dimension not in (2,3) or dm.shape!=(rows,dimension,dimension):
        raise ValueError('A physical3x2 or3x3 deformation and matched rest inverse required')
    if material.shape[0]!=rows or measure.shape!=(rows,):raise ValueError('Matched element material and measure required')
    mu=material[:,0];lam=material[:,:2].sum(-1)
    if not bool(torch.isfinite(f).all() & torch.isfinite(material).all() & torch.isfinite(measure).all()):
        raise ValueError('Finite deformation and material required')
    if bool(((mu<0)|(material[:,1]<0)|(measure<=0)).any()):raise ValueError('Nonnegative Lamé data and positive measure required')
    eigen=f.new_zeros(batch,rows,dimension)
    frame=torch.eye(dimension,device=f.device,dtype=f.dtype).expand(batch,rows,dimension,dimension)
    active=torch.where(lam>0)[0]
    if len(active):
        values,vectors=so3.eigh_zero_safe(second_piola(f[:,active],material[active]))
        eigen=eigen.index_copy(1,active,values.clamp_min(0));frame=frame.index_copy(1,active,vectors)
    m=torch.cat((-dm.sum(-2,keepdim=True),dm),-2)
    shape=torch.einsum('rsa,brap->brsp',m,frame)
    eye=torch.eye(3,device=f.device,dtype=f.dtype)
    jacobian=torch.einsum('brsp,ij->bripsj',shape,eye).flatten(2,3)
    weight=(eigen[:,:,None].expand(-1,-1,3,-1)*measure[None,:,None,None]).flatten(2,3)
    return torch.nn.functional.pad(jacobian,(0,3)),weight
