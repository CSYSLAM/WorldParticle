"""Conditional cloth-block refinement using the existing frozen operator.

This is an explicit optional analytic experiment, not another VBD solver.
It reuses H, forces and its diagonal; no collision or force assembly occurs.
"""
import torch
from .protected_response import metric_action


def correct(scene,metric,residual,update,*,iterations=4):
    if not isinstance(iterations,int) or not 0<=iterations<=16:raise ValueError('Use 0..16 declared cloth linear iterations')
    if iterations==0:return update
    ids=torch.where((scene.kind==1)&scene.movable)[0]
    if not len(ids):return update
    diagonal=metric.diagonal[:,ids,:3,:3].double()
    with torch.no_grad():
        inverse=torch.linalg.inv_ex(diagonal,check_errors=False)
        if bool((inverse.info!=0).any()) or not bool(torch.isfinite(inverse.inverse).all()):
            raise ValueError('Invalid existing cloth block preconditioner')
        inverse=inverse.inverse
    def restrict(value):return value[:,ids,:3]
    def lift(value):
        local=torch.nn.functional.pad(value,(0,3))
        return update.new_zeros(update.shape).index_copy(1,ids,local.to(update))
    def apply(value):return restrict(metric_action(metric,lift(value))).double()
    rhs=-restrict(residual.double()+metric_action(metric,update.double()))
    r=rhs;z=(inverse@r[...,None])[...,0];direction=z
    correction=torch.zeros_like(rhs);rz=(r*z).sum((1,2))
    for _ in range(iterations):
        image=apply(direction);curvature=(direction*image).sum((1,2))
        active=(rz>1e-30)&(curvature>1e-30)
        alpha=torch.where(active,rz/curvature.clamp_min(1e-30),0.)
        correction=correction+alpha[:,None,None]*direction
        r=r-alpha[:,None,None]*image
        z=(inverse@r[...,None])[...,0];next_rz=(r*z).sum((1,2))
        beta=torch.where(active,next_rz/rz.clamp_min(1e-30),0.)
        direction=z+beta[:,None,None]*direction;rz=next_rz
    if not bool(torch.isfinite(correction).all()):raise ValueError('Nonfinite cloth linear correction')
    return update+lift(correction)
