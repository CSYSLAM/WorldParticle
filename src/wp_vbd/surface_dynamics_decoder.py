"""Conditional mesh decoder over frozen shared latents and causal features.

No contact query, force, Hessian, solve or state correction is performed.
Messages predict scalar coefficients; the caller owns physical vector bases,
time-scaled bounds and the unchanged accepted-state integration.
"""
import torch
from torch import nn


class SurfaceDynamicsDecoder(nn.Module):
    def __init__(self,width,hidden=128,layers=3,residual_endpoint=False):
        super().__init__()
        self.input=nn.Sequential(nn.LayerNorm(width+37),nn.Linear(width+37,hidden),nn.SiLU())
        self.messages=nn.ModuleList([nn.Sequential(nn.LayerNorm(2*hidden+8),nn.Linear(2*hidden+8,hidden),
            nn.SiLU(),nn.Linear(hidden,hidden)) for _ in range(layers)])
        self.updates=nn.ModuleList([nn.Sequential(nn.LayerNorm(2*hidden),nn.Linear(2*hidden,hidden),
            nn.SiLU(),nn.Linear(hidden,hidden)) for _ in range(layers)])
        self.output=nn.Linear(hidden,16)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.endpoint_delta=nn.Linear(hidden,8) if residual_endpoint else None
        self.residual_input=None;self.residual_messages=None;self.residual_updates=None;self.residual_defect=None;self.residual_geometry=None
        self.residual_object_scale=False
        self.residual_load_support=False
        self.normal_bending=None
        self.contact_response=None
        self.contact_feature_source='material'
        self.contact_response_version=1
        self.contact_tangent=None
        if self.endpoint_delta is not None:
            nn.init.zeros_(self.endpoint_delta.weight);nn.init.zeros_(self.endpoint_delta.bias)

    def enable_normal_bending(self):
        """Add a zero field while preserving every validated old tensor."""
        if self.residual_input is None:raise ValueError('Normal bending needs the material feature trunk')
        hidden=self.endpoint_delta.in_features
        self.normal_bending=nn.Sequential(nn.LayerNorm(hidden+23),nn.Linear(hidden+23,hidden),nn.SiLU(),nn.Linear(hidden,4))
        nn.init.zeros_(self.normal_bending[-1].weight);nn.init.zeros_(self.normal_bending[-1].bias)

    def enable_contact_response(self,version=1):
        if self.residual_input is None:raise ValueError('Contact response needs the existing material feature trunk')
        if version not in (1,2,3):raise ValueError('Unknown contact response version')
        self.contact_response_version=version;hidden=self.endpoint_delta.in_features
        self.contact_response=(nn.Linear(hidden,16) if version==1 else
            nn.Sequential(nn.LayerNorm(hidden+31),nn.Linear(hidden+31,hidden),nn.SiLU(),nn.Linear(hidden,2 if version==3 else 16)))
        last=self.contact_response if version==1 else self.contact_response[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)

    @staticmethod
    def contact_context(scene,state,start,dt,features,ids,contact,seed_velocity,*,return_tangent=False,friction_only=False,paired_velocity=None):
        """Existing A1 ledger only: signed tangent motion and local margins."""
        if seed_velocity is None:raise ValueError('Contact context requires the independent A1 endpoint velocity')
        if paired_velocity is not None and not return_tangent:
            raise ValueError('Paired transport requires tangent observations')
        result=features.nodes.new_zeros(len(state.x),len(ids),12)
        candidates=getattr(scene,'candidates',None)
        if candidates is None or contact is None or 'soft_rows' not in contact:
            if paired_velocity is not None:
                empty=state.x.new_zeros(len(state.x),len(ids),3)
                return result,empty,empty
            return (result,state.x.new_zeros(len(state.x),len(ids),3)) if return_tangent else result
        from .actuated_response import actuated_nodes
        from . import math3d as so3
        soft=candidates.soft;ports=soft.ports;row=contact['soft_rows']
        with torch.no_grad():
            eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
            active=eligible&(row['raw_depth']>1e-7)&actuated_nodes(scene)[ports.ids[:,0]][None]
            if friction_only:
                active=active&(row['normal_load']>0)&(candidates.soft_material.friction>0)[None]
            jac=ports.relative_jacobian(row['jacobian'])
            relative=torch.einsum('brsci,brsi->brc',jac,seed_velocity.detach()[:,ports.ids])
            relative=relative+so3.rotate(start.q[:,ports.ids[:,0]],soft.body_local_velocity[None])
            normal=soft.normal.to(relative);tangent=relative-(relative*normal[None]).sum(-1,keepdim=True)*normal[None]
            gravity=scene.gravity.to(relative).norm(dim=-1).mean().clamp_min(1e-3)
            velocity_scale=gravity*dt+1e-6*scene.length/dt
            mu=candidates.soft_material.friction.to(relative)[None]
            capacity=(mu*row['normal_load']-row['tangent_force'].norm(dim=-1)).clamp_min(0)
            weights=ports.weights[:,1].to(relative).clamp_min(0)*(ports.owners>=0)*(scene.kind[ports.ids]==1)
            if return_tangent:weights=weights*(ports.weights[:,1]>1e-8)
            row_mass=(scene.mass[ports.ids].to(relative)*weights).sum(-1).clamp_min(1e-12)
            stats=torch.stack((torch.log1p(row['raw_depth'].clamp_min(0)/soft.radius.to(relative).clamp_min(1e-6)[None]),
                torch.log1p(mu.expand_as(capacity)),torch.log1p(capacity/(row_mass*gravity)[None]),
                torch.log1p(tangent.norm(dim=-1)/velocity_scale)),-1)
            weight=active[...,None]*weights[None]
            denominator=relative.new_zeros(len(relative),scene.n).index_add(1,ports.ids.flatten(),weight.flatten(1,2))
            values=torch.cat((tangent/velocity_scale,stats),-1)
            average=relative.new_zeros(len(relative),scene.n,7).index_add(1,ports.ids.flatten(),(values[:,:,None]*weight[...,None]).flatten(1,2))
            average=(average/denominator.clamp_min(1e-12)[...,None])[:,ids]
            paired_tangent=None
            if paired_velocity is not None:
                paired=torch.einsum('brsci,brsi->brc',jac,paired_velocity.detach()[:,ports.ids])
                paired=paired+so3.rotate(start.q[:,ports.ids[:,0]],soft.body_local_velocity[None])
                paired=paired-(paired*normal[None]).sum(-1,keepdim=True)*normal[None]
                accumulated=relative.new_zeros(len(relative),scene.n,3).index_add(1,ports.ids.flatten(),
                    (paired[:,:,None]*weight[...,None]).flatten(1,2))
                paired_tangent=(accumulated/denominator.clamp_min(1e-12)[...,None])[:,ids]
            activity=features.polar[:,ids,:3].norm(dim=-1).sum(-1)
            material=features.material_directions[:,ids]/activity.clamp_min(1e-6)[...,None,None]
            material=material/(material.square().sum(-1,keepdim=True)+1e-4).sqrt()
            polar=features.polar[:,ids]/(features.polar[:,ids].square().sum(-1,keepdim=True)+1e-10).sqrt()
            basis=torch.cat((polar,material),-2).to(average)
            projected=(average[...,:3].unsqueeze(-2)*basis).sum(-1)
            result=torch.cat((projected.tanh(),average[:,:,3:]),-1).to(features.nodes)
        if paired_velocity is not None:return result,average[...,:3]*velocity_scale,paired_tangent
        return (result,average[...,:3]*velocity_scale) if return_tangent else result

    def enable_residual_trunk(self,*,geometry=False,object_scale=False,load_support=False):
        """Fork only material features; zero heads preserve the old response."""
        import copy
        if self.endpoint_delta is None:raise ValueError('Residual trunk requires an endpoint head')
        if self.residual_input is None:
            self.residual_input=copy.deepcopy(self.input)
            self.residual_messages=copy.deepcopy(self.messages)
            self.residual_updates=copy.deepcopy(self.updates)
            self.residual_defect=nn.Linear(self.endpoint_delta.in_features,8)
            nn.init.zeros_(self.residual_defect.weight);nn.init.zeros_(self.residual_defect.bias)
        if geometry and self.residual_geometry is None:
            hidden=self.endpoint_delta.in_features
            self.residual_geometry=nn.Sequential(nn.Linear(19,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        if object_scale and not geometry:raise ValueError('Object scale requires explicit residual geometry')
        if load_support and not geometry:raise ValueError('Load-aware support requires explicit residual geometry')
        self.residual_object_scale=bool(object_scale)
        self.residual_load_support=bool(load_support)

    @staticmethod
    def material_groups(scene, *, object_scale):
        key=(id(scene.object_id),scene.object_id._version,id(scene.kind),scene.kind._version,
            id(scene.movable),scene.movable._version,object_scale,
            id(scene.rest_x),scene.rest_x._version,id(scene.mass),scene.mass._version)
        cache_name='_surface_residual_object_groups_scaled' if object_scale else '_surface_residual_object_groups_unscaled'
        cached=getattr(scene,cache_name,None)
        if cached is None or cached[0]!=key:
            # The message graph includes prescribed cloth vertices too;
            # they provide support geometry even though output_ids excludes
            # them. Omitting them leaves negative scatter group indices.
            all_ids=torch.where(scene.kind==1)[0]
            objects,groups=torch.unique(scene.object_id[all_ids],sorted=True,return_inverse=True)
            mapping=torch.full(scene.object_id.shape,-1,device=scene.object_id.device,dtype=torch.long);mapping[all_ids]=groups
            radius=None
            if object_scale:
                mass0=scene.mass[all_ids].double().clamp_min(1e-12);rest=scene.rest_x[all_ids].double()
                total0=mass0.new_zeros(len(objects)).index_add(0,groups,mass0)
                center0=rest.new_zeros(len(objects),3).index_add(0,groups,rest*mass0[:,None])/total0[:,None]
                radius=(mass0.new_zeros(len(objects)).index_add(0,groups,(rest-center0[groups]).square().sum(-1)*mass0)/total0).sqrt().clamp_min(1e-8)
            cached=(key,mapping,len(objects),radius);setattr(scene,cache_name,cached)
        return cached

    @staticmethod
    def geometry_features(scene,state,features,ids,flags,*,object_scale=False,load_support=False,contact=None,return_vectors=False):
        """Object/support-relative location in existing physical directions.

        Dynamic coordinates remain on device and differentiable. No scene
        ID, future pose, collision query, force, H or physical solve is used.
        Dot products avoid introducing an arbitrary world-coordinate frame.
        """
        cached = SurfaceDynamicsDecoder.material_groups(scene, object_scale=object_scale)
        # The old material field and normal field use different scales in
        # the same forward. Keep both immutable groupings instead of evicting
        # each other and repeating dynamic-size GPU unique operations.
        scene._surface_residual_object_groups=cached
        _,mapping,count,radius=cached;groups=mapping[ids];x=state.x[:,ids];mass=scene.mass[ids].to(x).clamp_min(1e-12)
        total=mass.new_zeros(count).index_add(0,groups,mass)
        center=x.new_zeros(len(x),count,3).index_add(1,groups,x*mass[None,:,None])/total.clamp_min(1e-12)[None,:,None]
        if load_support:
            # A sliding table contact is not a kinematic attachment. Its
            # local flag remains in node_input, but must not outvote the
            # gripper merely because the table touches more vertices.
            fixed=flags[...,2].to(x)
            fixed_count=x.new_zeros(len(x),count).index_add(1,groups,fixed)
            supports=fixed/fixed_count[:,groups].clamp_min(1)
            candidates=getattr(scene,'candidates',None)
            while candidates is not None and not hasattr(candidates,'soft'):
                candidates=getattr(candidates,'base',None)
            if candidates is not None and contact is not None and 'soft_rows' in contact:
                from .actuated_response import actuated_nodes
                ports=candidates.soft.ports;row=contact['soft_rows']
                eligible=row.get('force_eligible',torch.ones_like(row['normal_load'],dtype=torch.bool))
                driven=actuated_nodes(scene)[ports.ids[:,0]]
                load=row['normal_load'].detach().to(x).clamp_min(0)*eligible*driven[None]
                participant=ports.weights[:,1].to(x).clamp_min(0)*(ports.owners>=0)*(~scene.body[ports.ids])
                vertex_load=x.new_zeros(len(x),scene.n).index_add(1,ports.ids.flatten(),(load[...,None]*participant).flatten(1,2))[:,ids]
                # Normalize force for scale/mass conditioning only. This
                # does not add a force or change the contact law. A small
                # finite gravity floor also covers zero-gravity scenes.
                gravity=scene.gravity.to(x).norm(dim=-1).mean().clamp_min(1e-3)
                supports=supports+vertex_load/(total[groups]*gravity).clamp_min(1e-12)[None]
            support_count=x.new_zeros(len(x),count).index_add(1,groups,supports)
            # Prescribed boundaries have no release ambiguity. Keep their
            # exact old centroid when no driven contact is present.
            prior=.05*(fixed_count==0).to(x)
            support=(x.new_zeros(len(x),count,3).index_add(1,groups,x*supports[...,None])+prior[...,None]*center)/(support_count+prior)[...,None]
            present=support_count/(support_count+prior)
        else:
            supports=(flags[...,:2].sum(-1).clamp_max(1)+flags[...,2]).to(x)
            support_count=x.new_zeros(len(x),count).index_add(1,groups,supports)
            support=x.new_zeros(len(x),count,3).index_add(1,groups,x*supports[...,None])/support_count.clamp_min(1)[...,None]
            present=support_count>0;support=torch.where(present[...,None],support,center)
        length=radius[groups].to(x)[None,:,None] if object_scale else scene.length
        relative=(x-center[:,groups])/length;anchor=(x-support[:,groups])/length
        activity=features.polar[:,ids,:3].norm(dim=-1).sum(-1)
        direction=features.material_directions[:,ids]/activity.clamp_min(1e-6)[...,None,None]
        direction=direction/(direction.square().sum(-1,keepdim=True)+1e-4).sqrt()
        polar=features.polar[:,ids]/(features.polar[:,ids].square().sum(-1,keepdim=True)+1e-10).sqrt()
        basis=torch.cat((polar,direction),-2).to(x)
        value=torch.cat(((relative[:,:,None]*basis).sum(-1),(anchor[:,:,None]*basis).sum(-1),
            relative.square().sum(-1,keepdim=True),anchor.square().sum(-1,keepdim=True),
            present[:,groups,None].to(x)),-1).to(features.nodes)
        return (value,relative,anchor) if return_vectors else value

    @staticmethod
    def normal_context(scene,state,start,features,ids,flags,contact,*,return_anchor=False,return_unit_normal=False):
        """Two polar normal directions, independent of tiny bending forces.

        n*(n dot g) and n*(n dot anchor) do not depend on mesh winding.
        On a flat patch every such velocity has zero first-order membrane
        strain, while its spatial variation can create genuine bending.
        """
        geometry,_,anchor=SurfaceDynamicsDecoder.geometry_features(scene,state,features,ids,flags,
            object_scale=True,load_support=True,contact=contact,return_vectors=True)
        key=(id(scene.triangles),scene.triangles._version,id(scene.kind),scene.kind._version)
        cached=getattr(scene,'_normal_bending_faces',None)
        if cached is None or cached[0]!=key:
            faces=scene.triangles[(scene.kind[scene.triangles]==1).all(-1)]
            cached=(key,faces);scene._normal_bending_faces=cached
        faces=cached[1];points=state.x[:,faces]
        area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
        normal=torch.zeros_like(state.x).index_add(1,faces.flatten(),area[:,:,None].expand(-1,-1,3,-1).flatten(1,2))[:,ids]
        normal=torch.nn.functional.normalize(normal,dim=-1,eps=1e-12)
        gravity=scene.gravity.to(normal)
        if gravity.ndim==1:gravity=gravity[None,None].expand(len(normal),len(ids),-1)
        elif gravity.ndim==2:gravity=gravity[None,ids] if len(gravity)>1 else gravity[None].expand(len(normal),len(ids),-1)
        else:gravity=gravity[:,ids]
        gravity_norm=gravity.norm(dim=-1,keepdim=True)
        g=gravity/gravity_norm.clamp_min(1e-12)
        signed_g=(normal*g).sum(-1,keepdim=True);signed_a=(normal*anchor).sum(-1,keepdim=True)
        directions=torch.stack((normal*signed_g/(signed_g.square()+.01).sqrt(),
            normal*signed_a/(signed_a.square()+.0025).sqrt()),-2)
        _,mapping,count,radius=scene._surface_residual_object_groups;groups=mapping[ids]
        mass=scene.mass[ids].to(normal).clamp_min(1e-12)
        total=mass.new_zeros(count).index_add(0,groups,mass)
        center_v=normal.new_zeros(len(normal),count,3).index_add(1,groups,start.v[:,ids]*mass[None,:,None])/total[None,:,None]
        speed=(gravity_norm.clamp_min(.001)*radius[groups].to(normal)[None,:,None]).sqrt()
        relative_v=(start.v[:,ids]-center_v[:,groups])/speed
        rates=(relative_v[:,:,None]*directions).sum(-1).tanh()
        scalars=torch.cat((signed_g.square(),signed_a.square(),rates),-1).to(geometry)
        result=(geometry,scalars,directions)
        if return_anchor:result=(*result,anchor)
        if return_unit_normal:result=(*result,normal)
        return result

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
        # Old checkpoints initialize the new feature fork from their actual
        # trained trunk, not the constructor's random parameters. New output
        # heads stay zero and are reported as missing in a legacy migration.
        if self.residual_input is not None:
            for destination,source in (('residual_input','input'),('residual_messages','messages'),('residual_updates','updates')):
                for key in getattr(self,source).state_dict():
                    target=prefix+destination+'.'+key;original=prefix+source+'.'+key
                    if target not in state_dict and original in state_dict:state_dict[target]=state_dict[original].clone()
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs)

    def __getitem__(self,index):
        if index==-1:return self.output
        raise IndexError(index)

    @staticmethod
    def graph(scene,output_ids):
        triangles=getattr(scene,'triangles',None)
        key=(id(scene.kind),scene.kind._version,id(triangles),getattr(triangles,'_version',-1),
            id(scene.movable),scene.movable._version)
        cached=getattr(scene,'_surface_dynamics_decoder_graph',None)
        if cached is not None and cached[0]==key:return cached[1:]
        ids=torch.where(scene.kind==1)[0]
        mapping=torch.full((scene.n,),-1,device=ids.device,dtype=torch.long)
        mapping[ids]=torch.arange(len(ids),device=ids.device)
        faces=triangles[(scene.kind[triangles]==1).all(-1)] if triangles is not None else ids.new_empty(0,3)
        edges=torch.cat((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        edges=torch.cat((edges,edges.flip(-1)))
        edges=torch.unique(mapping[edges],dim=0)
        source,target=edges.unbind(-1)
        degree=torch.bincount(target,minlength=len(ids)).clamp_min(1)
        rest=(scene.rest_x[ids[source]]-scene.rest_x[ids[target]]).norm(dim=-1).clamp_min(1e-9)
        result=(ids,source,target,degree,rest,mapping[output_ids])
        scene._surface_dynamics_decoder_graph=(key,*result)
        return result

    @staticmethod
    def contact_flags(scene,state,contact):
        flags=state.x.new_zeros(len(state.x),scene.n,3)
        flags[...,2]=~scene.movable
        candidates=getattr(scene,'candidates',None)
        while candidates is not None and not hasattr(candidates,'soft'):candidates=getattr(candidates,'base',None)
        if candidates is None or contact is None or 'soft_rows' not in contact:return flags
        ports=candidates.soft.ports;row=contact['soft_rows']
        from .actuated_response import actuated_nodes
        eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
        active=eligible&(row['raw_depth']>1e-7)
        driven=actuated_nodes(scene)[ports.ids[:,0]]
        participants=(ports.weights[:,1]>1e-8)&(ports.owners>=0)&~scene.body[ports.ids]
        values=active[...,None,None]*participants[None,...,None]*torch.stack((driven,~driven),-1)[None,:,None]
        counts=flags.new_zeros(len(state.x),scene.n,2).index_add(1,ports.ids.flatten(),values.to(flags).flatten(1,2))
        flags[...,:2]=counts.clamp_max(1)
        return flags

    @staticmethod
    def contact_neighborhood(scene,state,contact,output_ids,hops,*,outer_ring=False,minimum_depth=1e-7):
        """Current actuated contacts plus mesh rings, for residual trust.

        This restricts only the optional new neural field. Existing A1 and
        neural updates remain active on every movable cloth vertex.
        """
        from .actuated_response import material_boundary_nodes
        boundary=material_boundary_nodes(scene,contact,state.x,minimum_depth=minimum_depth)
        ids,source,target,_,_,outputs=SurfaceDynamicsDecoder.graph(scene,output_ids)
        mask=boundary[:,ids]
        for _ in range(hops):
            neighbors=torch.zeros_like(mask,dtype=torch.int32).index_add(1,target,mask[:,source].to(torch.int32))
            mask=mask|(neighbors>0)
        if outer_ring:
            neighbors=torch.zeros_like(mask,dtype=torch.int32).index_add(1,target,mask[:,source].to(torch.int32))
            return mask[:,outputs],(mask|(neighbors>0))[:,outputs]
        return mask[:,outputs]

    @staticmethod
    def driven_contact_neighborhood(scene,state,contact,output_ids):
        """Actual actuated cloth contacts and one blending ring; no fixed pins."""
        ids,source,target,_,_,outputs=SurfaceDynamicsDecoder.graph(scene,output_ids)
        active=SurfaceDynamicsDecoder.contact_flags(scene,state,contact)[:,ids,0]>0
        neighbor=torch.zeros_like(active,dtype=torch.int32).index_add(1,target,active[:,source].to(torch.int32))>0
        return active[:,outputs],neighbor[:,outputs]&~active[:,outputs]

    def forward(self,scene,state,start,dt,features,latent,material_adapter,contact,output_ids,*,normal_context=None,seed_velocity=None):
        from .surface_material_features import normalized_material
        ids,source,target,degree,rest,outputs=self.graph(scene,output_ids)
        material=normalized_material(scene,features,dt)
        base=torch.cat((latent[:,ids],features.strain_nodes[:,ids]),-1)
        if material_adapter is not None:base=base+material_adapter(material[:,ids])
        flags=self.contact_flags(scene,state,contact)[:,ids].to(base)
        node_input=torch.cat((base,features.nodes[:,ids],material[:,ids],flags),-1)
        value=self.input(node_input)
        edge=state.x[:,ids[source]]-state.x[:,ids[target]]
        length=edge.norm(dim=-1).clamp_min(1e-12)
        rate=((start.v[:,ids[source]]-start.v[:,ids[target]])*edge).sum(-1)/length
        strain=.5*(features.strain_nodes[:,ids[source]]+features.strain_nodes[:,ids[target]])
        edge_material=.5*(material[:,ids[source]]+material[:,ids[target]])
        geometry=torch.cat(((length/rest).log()[...,None],(rate*dt/rest)[...,None],strain,edge_material),-1).to(value)
        for message,update in zip(self.messages,self.updates):
            sent=message(torch.cat((value[:,source],value[:,target],geometry),-1))
            received=torch.zeros_like(value).index_add(1,target,sent)/degree[None,:,None]
            value=value+.1*update(torch.cat((value,received),-1))
        output=self.output(value[:,outputs])
        residual_value=value
        if self.residual_input is not None:
            residual_value=self.residual_input(node_input)
            if self.residual_geometry is not None:
                residual_value=residual_value+self.residual_geometry(self.geometry_features(scene,state,features,ids,flags,
                    object_scale=self.residual_object_scale,load_support=self.residual_load_support,contact=contact))
            for message,update in zip(self.residual_messages,self.residual_updates):
                sent=message(torch.cat((residual_value[:,source],residual_value[:,target],geometry),-1))
                received=torch.zeros_like(residual_value).index_add(1,target,sent)/degree[None,:,None]
                residual_value=residual_value+.1*update(torch.cat((residual_value,received),-1))
        if self.endpoint_delta is not None:output=torch.cat((output,self.endpoint_delta(residual_value[:,outputs])),-1)
        if self.residual_defect is not None:output=torch.cat((output,self.residual_defect(residual_value[:,outputs])),-1)
        if self.normal_bending is not None:
            if normal_context is None:raise ValueError('Prepared normal bending context required')
            location,scalars,_=normal_context
            normal_input=torch.cat((residual_value,location,scalars),-1)
            output=torch.cat((output,self.normal_bending(normal_input[:,outputs])),-1)
        if self.contact_response is not None:
            contact_features=value if self.contact_feature_source=='legacy' else residual_value
            if self.contact_response_version>=2:
                location=(normal_context[0] if normal_context is not None else self.geometry_features(scene,state,features,ids,flags,object_scale=True,load_support=True,contact=contact))
                if self.contact_response_version==3:
                    context,tangent=self.contact_context(scene,state,start,dt,features,ids,contact,seed_velocity,return_tangent=True)
                    self.contact_tangent=tangent[:,outputs]
                else:context=self.contact_context(scene,state,start,dt,features,ids,contact,seed_velocity)
                contact_features=torch.cat((torch.nn.functional.layer_norm(contact_features,(contact_features.shape[-1],)),location,context),-1)
            output=torch.cat((output,self.contact_response(contact_features[:,outputs])),-1)
        return output
