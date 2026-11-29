"""Joint body/material endpoint corrections over the existing shared latent.

Only driven articulation components with current surface candidates are
active. No target pose, new query, force, inverse or solver is introduced.
"""
import torch
from torch import nn
from . import math3d as so3


def components(scene):
    spec=getattr(scene,'joint_spec',None)
    if spec is None:return None,0
    tensors=(spec.owners,spec.enabled,spec.drive_k,spec.drive_d,scene.body,scene.movable)
    key=tuple((id(t),t._version) for t in tensors)
    cached=getattr(scene,'_surface_body_components',None)
    if cached is not None and cached[0]==key:return cached[1:]
    owners=spec.owners.detach().cpu().tolist()
    enabled=(spec.enabled&((spec.drive_k>0).any(-1)|(spec.drive_d>0).any(-1))).cpu().tolist()
    body=scene.body.cpu().tolist();mobile=scene.movable.cpu().tolist()
    world=getattr(scene,'world',scene.n-1);parent=list(range(scene.n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b in owners:
        if a!=world and b!=world:parent[root(b)]=root(a)
    driven={root(b) for (a,b),active in zip(owners,enabled) if active and b!=world}
    roots=sorted(driven);lookup={r:i for i,r in enumerate(roots)}
    mapping=torch.tensor([lookup.get(root(i),-1) if body[i] and mobile[i] and i!=world else -1
                          for i in range(scene.n)],device=scene.device,dtype=torch.long)
    scene._surface_body_components=(key,mapping,len(roots))
    return mapping,len(roots)


class SurfaceBodyResponse(nn.Module):
    def __init__(self,width,hidden=128):
        super().__init__()
        self.output=nn.Sequential(nn.LayerNorm(width+76),nn.Linear(width+76,hidden),
                                  nn.SiLU(),nn.Linear(hidden,12))
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)
        self.last_mask=None

    def forward(self,scene,state,dt,features,latent,contact,material_ids,context,linear,angular,factor):
        empty=torch.zeros((*state.x.shape[:-1],6),device=state.x.device,dtype=state.x.dtype)
        self.last_mask=None
        candidates=getattr(scene,'candidates',None)
        if contact is None or 'soft_rows' not in contact or candidates is None or not hasattr(candidates,'soft'):
            return empty,empty
        mapping,count=components(scene)
        if not count:return empty,empty
        ids=torch.where(mapping>=0)[0];group=mapping[ids]
        if not len(ids):return empty,empty
        ports=candidates.soft.ports;row=contact['soft_rows']
        with torch.no_grad():
            weights=ports.weights[:,1].to(context).clamp_min(0)
            surface=(scene.kind[ports.ids]==1)&(weights>1e-8)
            owner_group=mapping[ports.ids[:,0]];safe=owner_group.clamp_min(0)
            eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
            eligible=eligible&surface.any(-1)[None]&(owner_group>=0)[None]
            seen=context.new_zeros(len(state.x),count).index_add(1,safe,eligible.to(context))
            expanded=context.new_zeros(len(state.x),scene.n,12).index_copy(1,material_ids,context)
            row_context=(expanded[:,ports.ids]*weights[None,...,None]*surface[None,...,None]).sum(-2)
            averaged=context.new_zeros(len(state.x),count,12).index_add(1,safe,row_context*eligible[...,None])
            averaged=averaged/seen.clamp_min(1)[...,None]
            active=(seen[:,group]>0)[...,None]
            self.last_mask=torch.zeros(len(state.x),scene.n,device=state.x.device,dtype=torch.bool).index_copy(1,ids,active[...,0])
            rotation=so3.matrix(state.q[:,ids]).to(latent)
            def local_vectors(v):
                unit=v/(v.square().sum(-1,keepdim=True)+1e-10).sqrt()
                return torch.einsum('bnki,bnij->bnkj',unit.to(rotation),rotation).flatten(-2)
            vectors=torch.cat((local_vectors(features.polar[:,ids]),local_vectors(features.axial[:,ids])),-1)
        inputs=torch.cat((latent[:,ids],features.nodes[:,ids],averaged[:,group],vectors),-1)
        coefficients=self.output(inputs).tanh().to(state.x.dtype)
        rotation=rotation.to(state.x)
        def bounded(first,limit):
            value=torch.einsum('bnij,bnj->bni',rotation,coefficients[...,first:first+3])*limit
            return value*(limit/(value.norm(dim=-1,keepdim=True)+limit).clamp_min(1e-30))*active
        lin=factor*linear[:,ids];ang=factor*angular[:,ids]
        dv=bounded(0,lin);dw=bounded(3,ang)
        dx=.5*dt*dv+.25*dt*bounded(6,lin)
        dq=.5*dt*dw+.25*dt*bounded(9,ang)
        return (empty.index_copy(1,ids,torch.cat((dx,dq),-1)),
                empty.index_copy(1,ids,torch.cat((dv,dw),-1)))
