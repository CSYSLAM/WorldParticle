"""Shared-latent, zero-initialized volume grasp translation compensation.

Two learned fractions correct position and endpoint velocity. The directions
come from current contact slip, not saved poses. Free material, a single
touch, zero friction and release get exactly zero expert response.
"""
import torch
from torch import nn

from . import math3d as so3
from .actuated_response import actuated_nodes


class GraspSlipExpert(nn.Module):
    def __init__(self,width=648,hidden=128,mode='interface'):
        super().__init__()
        if mode not in ('interface','center'):raise ValueError('Unknown grasp motion mode')
        self.mode=mode
        self.readout=nn.Sequential(nn.LayerNorm(width+8),nn.Linear(width+8,hidden),nn.SiLU(),nn.Linear(hidden,2))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)

    def forward(self,scene,state,start,latent,dt,contact,seed_velocity):
        empty=state.x.new_zeros(len(state.x),scene.n,2,6)
        c=getattr(scene,'candidates',None)
        if c is None or not hasattr(c,'soft') or contact is None or 'soft_rows' not in contact:return empty,None
        if len(state.x)!=1:raise ValueError('One owned physical scene per grasp expert')
        soft=c.soft;p=soft.ports;row=contact['soft_rows']
        if not len(p.owners):return empty,None
        tensors=(scene.kind,scene.movable,scene.object_id,scene.mass)
        key=tuple((id(t),t._version) for t in tensors)
        if getattr(scene,'_slip_expert_key',None)!=key:
            volume=torch.where(scene.kind==0)[0]
            labels,groups=torch.unique(scene.object_id[volume],sorted=True,return_inverse=True)
            mapping=torch.full((scene.n,),-1,device=state.x.device,dtype=torch.long);mapping[volume]=groups
            fixed=state.x.new_zeros(len(labels)).index_add(0,groups,(~scene.movable[volume]).to(state.x.dtype))>0
            ids=volume[scene.movable[volume]]
            scene._slip_expert_plan=(ids,mapping,len(labels),fixed);scene._slip_expert_key=key
        ids,mapping,count,fixed=scene._slip_expert_plan
        if not len(ids):return empty,None
        with torch.no_grad():
            material=p.ids.gather(1,p.weights[:,1].argmax(-1)[:,None])[:,0]
            row_group=mapping[material];rigid=p.ids[:,0]
            eligible=row.get('force_eligible',torch.ones_like(row['normal_load'],dtype=torch.bool))[0]
            active=(row_group>=0)&eligible&(row['raw_depth'][0]>1e-7)&(row['normal_load'][0]>0)
            active &= actuated_nodes(scene)[rigid]&(c.soft_material.friction>0)
            index=torch.where(active)[0]
            if not len(index):return empty,None
            group=row_group[index];owner=rigid[index];normal=soft.normal[index].to(state.x)
            weight=(row['normal_load'][0,index]*c.soft_material.friction[index]).detach().to(state.x)
            total=state.x.new_zeros(count).index_add(0,group,weight).clamp_min(1e-30)
            gram=state.x.new_zeros(count,3,3).index_add(0,group,normal[:,:,None]*normal[:,None,:]*weight[:,None,None])
            _,basis=so3.eigh_zero_safe(gram);axis=basis[:,:,-1]
            along=(normal*axis[group]).sum(-1)
            low=state.x.new_full((count,),float('inf'));high=-low.clone()
            low.scatter_reduce_(0,group,along,reduce='amin',include_self=True)
            high.scatter_reduce_(0,group,along,reduce='amax',include_self=True)
            first=torch.full((count,),scene.n,device=ids.device,dtype=torch.long);last=torch.full_like(first,-1)
            first.scatter_reduce_(0,group,owner,reduce='amin',include_self=True);last.scatter_reduce_(0,group,owner,reduce='amax',include_self=True)
            bilateral=(low<-.7)&(high>.7)&(first!=last)&~fixed
            groups=mapping[ids];mass=scene.mass[ids].to(state.x)
            object_mass=state.x.new_zeros(count).index_add(0,groups,mass).clamp_min(1e-30)
            surface=so3.rotate(start.q[:,owner],soft.body_local_velocity[index][None])*dt
            if self.mode=='center':
                def center(x):return x.new_zeros(1,count,3).index_add(1,groups,x[:,ids]*mass[None,:,None])/object_mass[None,:,None]
                previous_center=center(start.x);current_center=center(state.x)
                local=so3.rotate(so3.conjugate(start.q[:,owner]),previous_center[:,group]-start.x[:,owner])
                transported=state.x[:,owner]+so3.rotate(state.q[:,owner],local)
                displacement=current_center[:,group]-transported+surface
                arm=current_center[:,group]-state.x[:,owner]
                rigid_velocity=seed_velocity[:,owner,:3]+torch.linalg.cross(seed_velocity[:,owner,3:],arm)
                velocity=(center(seed_velocity[...,:3])[:,group]-rigid_velocity)*dt+surface
            else:
                previous=soft.geometry(start,scene.body_com,jacobian=False)[0][:,index]
                current=row.get('point')
                if current is None:current=soft.geometry(state,scene.body_com,jacobian=False)[0]
                current=current[:,index]
                displacement=current[:,:,1]-current[:,:,0]-previous[:,:,1]+previous[:,:,0]+surface
                jac=p.relative_jacobian(row['jacobian'])[:,index]
                velocity=torch.einsum('brsci,brsi->brc',jac,seed_velocity[:,p.ids[index]])*dt+surface
            modes=torch.stack((displacement,velocity),-2)
            modes=modes-(modes*normal[None,:,None]).sum(-1,keepdim=True)*normal[None,:,None]
            mean=state.x.new_zeros(1,count,2,3).index_add(1,group,modes*weight[None,:,None,None])/total[None,:,None,None]
            gravity=scene.gravity.norm(dim=-1)
            if gravity.ndim:gravity=gravity.mean()
            capacity=total/(object_mass*gravity).clamp_min(1e-12)
            mu=state.x.new_zeros(count).index_add(0,group,c.soft_material.friction[index].to(state.x)*weight)/total
            physical=torch.stack((mean[0,:,0].norm(dim=-1)/scene.length,
                mean[0,:,1].norm(dim=-1)/scene.length,capacity.log1p(),mu,
                object_mass.log(),total.log1p(),total.new_full((count,),float(dt)).log(),bilateral.to(state.x.dtype)),-1)
            if self.mode=='center':
                remaining=(weight-row['tangent_force'][0,index].detach().norm(dim=-1)).clamp_min(0)
                remaining=state.x.new_zeros(count).index_add(0,group,remaining)
                global_budget=remaining*dt**2/(2*object_mass)
        pooled=latent.new_zeros(1,count,latent.shape[-1]).index_add(1,groups,
            latent[:,ids]*mass[None,:,None].to(latent))/object_mass[None,:,None].to(latent)
        raw=self.readout(torch.cat((pooled,physical[None].to(latent)),-1)).to(state.x.dtype)
        fraction=raw.clamp(0,1)
        support=capacity/(1+capacity)
        translation=-mean*fraction[...,None]*support[None,:,None,None]*bilateral[None,:,None,None]
        if self.mode=='center':
            norm=translation.norm(dim=-1)
            translation=translation*(global_budget[None,:,None]/norm.clamp_min(1e-30)).clamp_max(1)[...,None]
        value=torch.cat((translation[:,groups],translation.new_zeros(1,len(ids),2,3)),-1)*scene.dof[ids][None,:,None]
        result=empty.index_copy(1,ids,value)
        return result,dict(active_objects=bilateral.sum().detach(),fraction=fraction.detach(),
            scope='Shared latent learned fractions on object translation only; no material strain overwrite, pose attachment, stored grasp target or extra encoder call')
