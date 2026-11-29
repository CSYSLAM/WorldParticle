"""Remove rigid transport from a NEW internal material velocity field.

One small GPU tensor projection per material object; no contact queries,
force assembly or iteration. Existing parent fields are never modified.
"""
import torch


def internal_velocity(scene,state,ids,field,gain,limit):
    version=(id(scene.object_id),scene.object_id._version,id(ids),ids._version)
    cached=getattr(scene,'_internal_material_groups',None)
    if cached is None or cached[0]!=version:
        labels=scene.object_id[ids].detach().cpu()
        groups=[torch.where(labels==label)[0].to(ids.device) for label in torch.unique(labels).tolist()]
        scene._internal_material_groups=(version,groups)
    else:groups=cached[1]
    result=torch.zeros_like(field)
    eye=torch.eye(3,device=field.device,dtype=field.dtype)
    for group in groups:
        mass=scene.mass[ids[group]].to(field)
        support=gain[:,group].to(field)
        weight=mass[None]*support
        total=weight.sum(-1).clamp_min(1e-30)
        position=state.x[:,ids[group]].to(field)
        center=(weight[...,None]*position).sum(1)/total[:,None]
        radius=position-center[:,None]
        value=torch.where(support[...,None]>0,field[:,group],0.)
        translation=(mass[None,:,None]*value).sum(1)/total[:,None]
        angular=(mass[None,:,None]*torch.linalg.cross(radius,value)).sum(1)
        inertia=(weight[...,None,None]*(radius.square().sum(-1)[...,None,None]*eye-
                 radius[...,None]*radius[...,None,:])).sum(1)
        regularizer=1e-12*inertia.diagonal(dim1=-2,dim2=-1).sum(-1).clamp_min(1e-30)
        omega=torch.linalg.solve_ex(inertia+regularizer[:,None,None]*eye,angular[...,None],check_errors=False).result[...,0]
        balanced=value-support[...,None]*(translation[:,None]+torch.linalg.cross(omega[:,None],radius))
        # A common scalar retains both moment constraints while bounding
        # individual nodes; independent per-node clipping would break them.
        ratio=(limit[:,group]/balanced.norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_max(1.)
        ratio=torch.where(support[...,None]>0,ratio,1.)
        balanced=balanced*ratio.amin(1,keepdim=True)
        result=result.index_copy(1,group,balanced)
    return result
