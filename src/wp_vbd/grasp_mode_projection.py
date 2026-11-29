"""Contact-consistent translation mode for the learned volume increment.

Only N's field changes. The physical seed, DOFs, material strain variations,
friction forces and accepted pose history are never replaced or attached.
"""
import torch

from . import math3d as so3
from .actuated_response import actuated_nodes


def project(scene,state,fields,contact):
    if len(fields)!=1:raise ValueError('The native grasp-mode route supports one owned scene per call')
    c=getattr(scene,'candidates',None)
    if c is None or not hasattr(c,'soft') or 'soft_rows' not in contact:
        return fields,None
    tensors=(scene.kind,scene.movable,scene.object_id,scene.mass)
    key=tuple((id(t),t._version) for t in tensors)
    if getattr(scene,'_grasp_mode_key',None)!=key:
        volume=torch.where(scene.kind==0)[0]
        labels,group=torch.unique(scene.object_id[volume],sorted=True,return_inverse=True)
        mapping=torch.full((scene.n,),-1,device=fields.device,dtype=torch.long)
        mapping[volume]=group
        fixed=fields.new_zeros(len(labels)).index_add(0,group,(~scene.movable[volume]).to(fields.dtype))>0
        ids=volume[scene.movable[volume]]
        scene._grasp_mode_plan=(ids,mapping,len(labels),fixed)
        scene._grasp_mode_key=key
    ids,mapping,count,fixed=scene._grasp_mode_plan
    if not len(ids):return fields,None
    soft=c.soft;row=contact['soft_rows'];ports=soft.ports
    if not len(ports.owners):return fields,None
    with torch.no_grad():
        material=ports.ids.gather(1,ports.weights[:,1].argmax(-1)[:,None])[:,0]
        groups=mapping[material];rigid=ports.ids[:,0]
        eligible=row.get('force_eligible',torch.ones_like(row['normal_load'],dtype=torch.bool))
        selected=(groups>=0)&actuated_nodes(scene)[rigid]&(row['normal_load'][0]>0)&eligible[0]&(c.soft_material.friction>0)
        index=torch.where(selected)[0]
        if not len(index):return fields,None
        groups=groups[index];rigid=rigid[index]
        normal=soft.normal[index].to(fields)
        load=row['normal_load'][0,index].detach().to(fields)
        weights=load*c.soft_material.friction[index].to(fields)
        gram=fields.new_zeros(count,3,3).index_add(0,groups,normal[:,:,None]*normal[:,None,:]*weights[:,None,None])
        _,basis=so3.eigh_zero_safe(gram)
        axis=basis[:,:,-1]
        along=(normal*axis[groups]).sum(-1)
        low=fields.new_full((count,),float('inf'));high=fields.new_full((count,),-float('inf'))
        low.scatter_reduce_(0,groups,along,reduce='amin',include_self=True)
        high.scatter_reduce_(0,groups,along,reduce='amax',include_self=True)
        first=torch.full((count,),scene.n,device=fields.device,dtype=torch.long)
        last=torch.full((count,),-1,device=fields.device,dtype=torch.long)
        first.scatter_reduce_(0,groups,rigid,reduce='amin',include_self=True)
        last.scatter_reduce_(0,groups,rigid,reduce='amax',include_self=True)
        active=(low<-.7)&(high>.7)&(first!=last)&~fixed
        material_groups=mapping[ids]
        mass=scene.mass[ids].to(fields)
        total=fields.new_zeros(count).index_add(0,material_groups,mass).clamp_min(1e-30)
        center=fields.new_zeros(len(fields),count,3).index_add(1,material_groups,state.x[:,ids]*mass[None,:,None])/total[None,:,None]
        norm=fields.new_zeros(count).index_add(0,groups,weights).clamp_min(1e-30)
    mean=fields.new_zeros(len(fields),count,fields.shape[-2],3).index_add(
        1,material_groups,fields[:,ids,:,:3]*mass[None,:,None,None])/total[None,:,None,None]
    # The rigid field is evaluated at the material COM, so a common angular
    # increment transports the whole free body without inventing translation.
    arm=center[:,groups]-state.x[:,rigid]
    target=fields[:,rigid,:,:3]+torch.linalg.cross(fields[:,rigid,:,3:],arm[:,:,None].expand(-1,-1,fields.shape[-2],-1))
    target=fields.new_zeros(len(fields),count,fields.shape[-2],3).index_add(
        1,groups,target*weights[None,:,None,None])/norm[None,:,None,None]
    correction=(target-mean)*active[None,:,None,None]
    translation=fields[:,ids,:,:3]+correction[:,material_groups]
    value=torch.cat((translation,fields[:,ids,:,3:]),-1)*scene.dof[ids][None,:,None]
    value=torch.where(active[material_groups][None,:,None,None],value,fields[:,ids])
    result=fields.index_copy(1,ids,value)
    return result,dict(active_volume_objects=active.sum().detach(),
        maximum_translation_mode_change_m=correction[:,:,0].norm(dim=-1).amax().detach(),
        scope='Learned increment only at opposed driven contacts; no physical seed sliding/opening or material variations removed; not a grasp wrench certificate')
