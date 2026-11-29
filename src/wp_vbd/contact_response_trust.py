"""Bounded point-local trust for a learned same-interval contact correction.

No global system, H assembly, new inverse, collision query or network retry.
Normal trust preserves the current A1 gap while an actuated seed contact
is active. A1's own opening is retained; an already released seed is free.
Tangential corrections share the REMAINING Coulomb capacity of that seed.
"""
import torch

from .actuated_response import actuated_nodes


def filter_fields_with_surface_residual(scene,state,start,fields,dt,contact,mass_inverse,*,surface_residual=None,surface_residual_normal_authority=True,surface_residual_mode='legacy',surface_gap_tolerance=.0015,surface_contact_response=None,**kwargs):
    """Keep the legacy map; grant only the NEW residual bounded authority.

    Zero residual reproduces the parent, unlike enabling surface authority
    on all already-trained fields. Legacy N-only relative retraction spends
    no Coulomb capacity. The extra two fields share the seed's remaining
    capacity and the existing quarter-depth / 0.25 mm normal envelope.
    This adds one local contact projection, no physical solve or pose anchor.
    The optional gap_guard replaces only the extra-field map with a
    penetration guard; slip and opening then come from native supervision.
    """
    if surface_residual is None:
        return filter_fields(scene,state,start,fields,dt,contact,mass_inverse,**kwargs)
    if not kwargs.get('preserve_relative',False) or kwargs.get('allow_surface_slip_correction',False) or kwargs.get('allow_surface_normal_correction',False):
        raise ValueError('Residual authority requires unchanged legacy surface relative-increment trust')
    base,base_audit=filter_fields(scene,state,start,fields-surface_residual,dt,contact,mass_inverse,**kwargs)
    if surface_contact_response is not None:
        if surface_residual_mode!='gap_guard':raise ValueError('Mapped contact composition requires the existing residual gap guard')
        correction=surface_contact_response.contact_fields(scene,state,start,dt,base+surface_residual,
            kwargs['seed_velocity'],contact,mass_inverse=mass_inverse)
        surface_residual=surface_residual+correction
    if surface_residual_mode=='gap_guard':
        from .surface_gap_guard import guard
        extra,extra_audit=guard(scene,base,surface_residual,contact,mass_inverse,
            tolerance=surface_gap_tolerance,sweeps=kwargs.get('sweeps',2))
    elif surface_residual_mode=='legacy':
        extra,extra_audit=filter_fields(scene,state,start,surface_residual,dt,contact,mass_inverse,
            preserve_relative=True,allow_seed_slip_correction=True,seed_velocity=kwargs['seed_velocity'],
            allow_surface_slip_correction=True,allow_surface_normal_correction=surface_residual_normal_authority,
            sweeps=kwargs.get('sweeps',2))
    else:raise ValueError('Unknown surface residual contact map')
    if base_audit is None and extra_audit is None:return base+extra,None
    audit=dict(base_audit or {'sweeps':0})
    audit.update(sweeps=audit['sweeps']+(extra_audit or {}).get('sweeps',0),
        surface_residual_authority=extra_audit,
        surface_residual_normal_authority=surface_residual_normal_authority,
        surface_residual_mode=surface_residual_mode,
        learned_contact_after_parent=surface_contact_response is not None,
        authority_scope='Only new endpoint residual; legacy surface/volume contact rules retained')
    return base+extra,audit


def filter_fields(scene,state,start,fields,dt,contact,mass_inverse,*,sweeps=2,preserve_relative=False,
                  allow_seed_slip_correction=False,seed_velocity=None,correction_target_fields=None,expert_object_motion=False,
                  complete_grasp_friction=False,allow_surface_slip_correction=False,allow_surface_normal_correction=False):
    if allow_surface_normal_correction and not allow_surface_slip_correction:
        raise ValueError('Surface normal authority requires the native-supervised surface contact map')
    if allow_surface_slip_correction and not(allow_seed_slip_correction and preserve_relative):
        raise ValueError('Surface slip authority requires supervised seed-slip correction and relative contact trust')
    if complete_grasp_friction and (seed_velocity is None or correction_target_fields is not None):
        raise ValueError('Physical grasp friction completion requires seed velocity and no competing expert target')
    if correction_target_fields is not None and not allow_seed_slip_correction:
        raise ValueError('An expert contact target requires bounded seed-slip authority')
    if allow_seed_slip_correction and (not preserve_relative or seed_velocity is None):
        raise ValueError('Learned slip compensation requires relative-increment trust and analytic seed velocity')
    c=getattr(scene,'candidates',None)
    if c is None or not hasattr(c,'soft') or contact is None or 'soft_rows' not in contact:
        return fields,None
    soft=c.soft;row=contact['soft_rows'];ports=soft.ports
    rigid_enabled=bool(scene.metadata.get('rigid_contact_increment_trust',False)) and hasattr(c,'rigid') and 'rigid_rows' in contact
    if not len(ports.owners) and not (rigid_enabled and len(c.rigid.owners)):return fields,None
    with torch.no_grad():
        jac=ports.relative_jacobian(row['jacobian']).detach()
        owners=ports.ids;normal=soft.normal.to(fields)
        depth=row['raw_depth'].detach()
        eligible=row.get('force_eligible',torch.ones_like(depth,dtype=torch.bool)).bool()
        driven=actuated_nodes(scene)[owners[:,0]][None]
        mu=c.soft_material.friction.to(fields)[None]
        stiffness=c.soft_material.stiffness.to(fields)[None]
        existing=row['tangent_force'].detach().norm(dim=-1)
        seed_load=row['normal_load'].detach()
        if allow_seed_slip_correction or complete_grasp_friction:
            from . import math3d as so3
            previous=soft.geometry(start,scene.body_com,jacobian=False)[0]
            current=row.get('point')
            if current is None:current=soft.geometry(state,scene.body_com,jacobian=False)[0]
            surface=so3.rotate(start.q[:,ports.ids[:,0]],soft.body_local_velocity[None])*dt
            slip=current[:,:,1]-current[:,:,0]-previous[:,:,1]+previous[:,:,0]+surface
            endpoint=torch.einsum('brsci,brsi->brc',jac,seed_velocity.detach()[:,owners])*dt+surface
            seed_motion=torch.stack((slip,endpoint),-2)
            material=ports.ids.gather(1,ports.weights[:,1].argmax(-1)[:,None])[:,0]
            volume_rows=scene.kind[material]==0
            learned_rows=(volume_rows|(scene.kind[material]==1)) if allow_surface_slip_correction else volume_rows
            if complete_grasp_friction:
                complete_rows=volume_rows
        rigid_count=0
        if rigid_enabled and len(c.rigid.owners):
            from . import math3d as so3
            from .response_operator import skew
            r=c.rigid;rr=contact['rigid_rows'];rigid_count=len(r.owners)
            arms=so3.rotate(state.q[:,r.owners],r.points+r.offsets-scene.body_com[r.owners])
            eye=torch.eye(3,device=fields.device,dtype=fields.dtype).expand(*arms.shape[:-1],3,3)
            signs=fields.new_tensor([-1.,1.])[None,None,:,None,None]
            rigid_j=torch.cat((eye,-skew(arms)),dim=-1)*signs
            slots=max(owners.shape[-1],2)
            def pad_j(value):return torch.nn.functional.pad(value,(0,0,0,0,0,slots-value.shape[2]))
            jac=torch.cat((pad_j(jac),pad_j(rigid_j)),1)
            owners=torch.cat((torch.nn.functional.pad(owners,(0,slots-owners.shape[-1]),value=scene.world),
                              torch.nn.functional.pad(r.owners,(0,slots-2),value=scene.world)),0)
            normal=torch.cat((normal,r.normal.to(fields)),0)
            depth=torch.cat((depth,rr['raw_depth'].detach()),1)
            eligible=torch.cat((eligible,rr['active'].bool()),1)
            rigid_driven=actuated_nodes(scene)[r.owners].any(-1)&(r.owners!=scene.world).all(-1)
            driven=torch.cat((driven,rigid_driven[None]),1)
            mu=torch.cat((mu,r.mu.to(fields)[None]),1)
            stiffness=torch.cat((stiffness,r.material.to(fields)[None]),1)
            existing=torch.cat((existing,rr['tangent_force'].detach().norm(dim=-1)),1)
            seed_load=torch.cat((seed_load,rr['normal_load'].detach()),1)
            if allow_seed_slip_correction or complete_grasp_friction:
                # Rigid rows retain their verified relative-increment rule.
                seed_motion=torch.cat((seed_motion,fields.new_zeros(len(fields),rigid_count,fields.shape[-2],3)),1)
                volume_rows=torch.cat((volume_rows,torch.zeros(rigid_count,dtype=torch.bool,device=fields.device)))
                learned_rows=torch.cat((learned_rows,torch.zeros(rigid_count,dtype=torch.bool,device=fields.device)))
                if complete_grasp_friction:complete_rows=torch.cat((complete_rows,torch.zeros(rigid_count,dtype=torch.bool,device=fields.device)))
        inverse=mass_inverse.detach().to(fields)[:,owners]
        # Constrain only the learned increment from the CURRENT seed, not
        # A1's displacement from start. A decreasing but still positive gap
        # must not disable protection and let N open a thin grasp entirely.
        # Static/free owners never form a normal-retention anchor. A1 is
        # free to open the grasp; once seed depth is nonpositive N is free.
        retain=eligible&driven&(depth>1e-7)
        if complete_grasp_friction and not bool((complete_rows[None]&retain).any()):
            complete_grasp_friction=False
        normal_budget=torch.full_like(depth,1e-7)
        surface_normal_budget=None
        if allow_surface_normal_correction:
            surface_rows=learned_rows&~volume_rows
            surface_normal_budget=torch.minimum(.25*depth.clamp_min(0),torch.full_like(depth,.00025))*(dt*180)**2
            surface_normal_budget=surface_normal_budget*surface_rows[None]
        if allow_seed_slip_correction:
            normals=normal[None,:,None]
            tangent_seed=seed_motion-(seed_motion*normals).sum(-1,keepdim=True)*normals
            seed_norm=tangent_seed.norm(dim=-1)
            cancellation=-tangent_seed/seed_norm.clamp_min(1e-30)[...,None]
            covector=torch.einsum('brkc,brsci->brksi',cancellation,jac)
            support=torch.einsum('brksi,brsij,brksj->brk',covector,inverse,covector).clamp_min(0)
            capacity=(mu*seed_load-existing).clamp_min(0)*eligible
            # This bounds NN authority; it does not add a friction impulse.
            # The two output fields share the available inertial force scale.
            allowance=torch.minimum(seed_norm,capacity[...,None]*dt**2/fields.shape[-2]*support)
            # Legacy checkpoints retain volume-only authority. Surface
            # cancellation is an explicit checkpointed, native-supervised
            # extension, never automatic friction or a retained pose anchor.
            allowance=allowance*learned_rows[None,:,None]
        if not preserve_relative:
            capacity=(mu*seed_load-existing).clamp_min(0)*eligible
            # Position and terminal-velocity fields share the remaining
            # Coulomb budget in the force-budgeted prototype only.
            remaining=(capacity*dt**2/fields.shape[-2])[...,None].expand(-1,-1,fields.shape[-2]).clone()
            tolerance=fields.new_tensor(.1*float(scene.metadata.get('friction_epsilon',.01))*dt+1e-7)
    original=fields
    def relative(value):return torch.einsum('brsci,brski->brkc',jac,value[:,owners])
    def correct(value,direction,excess,active,budget=None):
        # Each row distributes an equal-and-opposite real-owner covector.
        # Leverage-weighted Jacobi damping handles shared nodes without
        # independently averaging their corrections (which loses reciprocity).
        active=active&(excess>0)
        projected=torch.einsum('brkc,brsci->brksi',direction.detach(),jac)
        response=torch.einsum('brsij,brksj->brksi',inverse,projected)
        diagonal=(projected*response).sum(-1).clamp_min(0)
        denominator=diagonal.sum(-1).clamp_min(1e-30)
        # A Gershgorin bound of the mass-normalized row Gram. Square-root
        # leverage handles duplicated contacts without oscillation, while a
        # heavy body shared by many rows does not freeze independent points.
        leverage=(diagonal/denominator[...,None]).sqrt()*active[...,None]
        node=value.new_zeros(len(value),scene.n,value.shape[-2]).index_add(
            1,owners.flatten(),leverage.transpose(2,3).flatten(1,2))
        row_degree=(leverage*node[:,owners].transpose(2,3)).sum(-1).clamp_min(1)
        multiplier=excess.clamp_min(0)/denominator/row_degree*active
        if budget is not None:multiplier=torch.minimum(multiplier,budget)
        delta=response*multiplier[...,None,None]
        correction=value.new_zeros(value.shape).index_add(1,owners.flatten(),delta.transpose(2,3).flatten(1,2))
        return value-correction,multiplier
    if complete_grasp_friction:
        # Complete the remaining static-friction impulse of THIS interval,
        # rather than geometrically preserving A1's already-sliding seed.
        # This is an explicit local physical repair, not learned output.
        normals=normal[None,:,None].expand(len(fields),-1,fields.shape[-2],-1)
        physical=complete_rows[None]&retain
        capacity=(mu*seed_load-existing).clamp_min(0)*physical
        remaining=(capacity*dt**2/fields.shape[-2])[...,None].expand(-1,-1,fields.shape[-2]).clone()
        base=seed_motion*complete_rows[None,:,None,None]
        for _ in range(sweeps):
            movement=relative(fields)
            component=(movement*normals).sum(-1)
            direction=normals*component.sign()[...,None]
            fields,_=correct(fields,direction,component.abs()-1e-7,retain[...,None].expand_as(component))
            movement=relative(fields);full=movement+base
            tangent=full-(full*normals).sum(-1,keepdim=True)*normals
            length=tangent.norm(dim=-1)
            with torch.no_grad():
                normal_move=(movement[...,0,:]*normal[None]).sum(-1)
                predicted_load=stiffness*(depth-normal_move).clamp_min(0)
                available=(mu*torch.minimum(seed_load,predicted_load)-existing).clamp_min(0)*physical
                remaining=torch.minimum(remaining,(available*dt**2/fields.shape[-2])[...,None])
                # Other rows keep geometric N-only trust, with no physical
                # repair of cloth, world support or rigid-payload motion.
                budget=torch.where(complete_rows[None,:,None],remaining,torch.full_like(remaining,float('inf')))
            fields,spent=correct(fields,tangent/length.clamp_min(1e-30)[...,None],length-1e-7,
                retain[...,None].expand_as(length),budget)
            remaining=(remaining-spent.detach()*complete_rows[None,:,None]).clamp_min(0)
        difference=original-fields
        return fields,dict(sweeps=sweeps,mode='explicit_remaining_coulomb_grasp_repair',
            protected_contact_rows=retain.sum().detach(),physical_friction_rows=physical.sum().detach(),
            maximum_position_correction_m=difference[...,0,:3].norm(dim=-1).amax().detach(),
            scope='Physical force-budgeted volume/actuated tangential completion using existing inverse masses; no saved pose anchor, new H assembly or additional encoder call; world/free/cloth motion not repaired')
    if preserve_relative:
        # A geometric retraction of the learned SAME-INTERVAL increment.
        # It preserves A1's actual slip/opening and is not an additional
        # friction force. No force-budget claim applies to this branch.
        desired_expert=None
        if correction_target_fields is not None:
            target_movement=relative(correction_target_fields)
            if expert_object_motion:
                normals=normal[None,:,None]
                tangent=target_movement-(target_movement*normals).sum(-1,keepdim=True)*normals
                length=tangent.norm(dim=-1)
                direction=tangent.detach()/length.detach().clamp_min(1e-30)[...,None]
                covector=torch.einsum('brkc,brsci->brksi',direction,jac)
                support=torch.einsum('brksi,brsij,brksj->brk',covector,inverse,covector).clamp_min(0)
                budget=capacity[...,None]*dt**2/fields.shape[-2]*support
                desired_expert=tangent*(budget/length.clamp_min(1e-30)).clamp_max(1)[...,None]
            else:
                amount=(target_movement*cancellation).sum(-1).clamp_min(0)
                desired_expert=cancellation*torch.minimum(amount,allowance)[...,None]
        for _ in range(sweeps):
            movement=relative(fields)
            if allow_seed_slip_correction:
                # Permit the network to REDUCE A1's tangential error. Zero
                # NN remains zero; no synthetic compensation is introduced.
                # Acceleration/reversal and normal opening remain excluded.
                current_allowance=allowance
                if surface_normal_budget is not None:
                    with torch.no_grad():
                        normal_move=(movement[...,0,:]*normal[None]).sum(-1)
                        normal_move=normal_move.clamp(-surface_normal_budget,surface_normal_budget)
                        predicted_load=stiffness*(depth-normal_move).clamp_min(0)
                        available=(mu*torch.minimum(seed_load,predicted_load)-existing).clamp_min(0)*eligible
                        current_allowance=torch.where(surface_rows[None,:,None],
                            torch.minimum(allowance,available[...,None]*dt**2/fields.shape[-2]*support),allowance)
                amount=(movement*cancellation).sum(-1).clamp_min(0)
                desired=(cancellation*torch.minimum(amount,current_allowance)[...,None]
                         if desired_expert is None else desired_expert)
                if surface_normal_budget is not None:
                    normals=normal[None,:,None]
                    normal_move=(movement*normals).sum(-1)
                    normal_part=normal_move.clamp(-surface_normal_budget[...,None],surface_normal_budget[...,None])
                    desired=desired+normal_part[...,None]*normals
                error=movement-desired
            else:error=movement
            norm=error.norm(dim=-1)
            fields,_=correct(fields,error/norm.clamp_min(1e-30)[...,None],norm-1e-7,
                retain[...,None].expand_as(norm))
        difference=original-fields
        return fields,dict(sweeps=sweeps,mode='learned_seed_slip_correction' if allow_seed_slip_correction else 'actuated_seed_relative_increment',
            maximum_removed_displacement_m=difference[...,0,:3].norm(dim=-1).amax().detach(),
            maximum_removed_velocity_displacement_m=difference[...,1,:3].norm(dim=-1).amax().detach(),
            protected_contact_rows=retain.sum().detach(),
            rigid_contact_rows=rigid_count,
            supervised_surface_slip_authority=allow_surface_slip_correction,
            supervised_surface_normal_authority=allow_surface_normal_correction,
            scope='N-only local retraction; optional bounded tangential cancellation of the seed error, no pose attachment or additional friction solve; released/world/free supports excluded')
    normal_directions=normal[None,:,None].expand(len(fields),-1,fields.shape[-2],-1)
    for _ in range(sweeps):
        movement=relative(fields)
        separation=(movement*normal_directions).sum(-1)
        fields,_=correct(fields,normal_directions,separation-normal_budget[...,None],
            retain[...,None].expand_as(separation))
        movement=relative(fields)
        normal_move=(movement*normal_directions).sum(-1)
        tangent=movement-normal_move[...,None]*normal_directions
        norm=tangent.norm(dim=-1)
        with torch.no_grad():
            predicted_load=stiffness*(depth-normal_move[...,0]).clamp_min(0)
            available=(mu*torch.minimum(seed_load,predicted_load)-existing).clamp_min(0)*eligible
            remaining=torch.minimum(remaining,(available*dt**2/fields.shape[-2])[...,None])
        fields,spent=correct(fields,tangent/norm.clamp_min(1e-30)[...,None],norm-tolerance,
            (remaining>0)&eligible[...,None],remaining)
        remaining=(remaining-spent.detach()).clamp_min(0)
    difference=original-fields
    audit=dict(sweeps=sweeps,maximum_removed_displacement_m=difference[...,0,:3].norm(dim=-1).amax().detach(),
        maximum_removed_velocity_displacement_m=difference[...,1,:3].norm(dim=-1).amax().detach(),
        protected_normal_rows=retain.sum().detach(),normal_retention_mode='current_seed_active_actuated_only',
        scope='Two local linear correction sweeps; A1 motion unchanged, released seeds/world separation/Coulomb sliding remain free')
    return fields,audit
