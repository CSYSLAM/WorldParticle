"""Export an actual A1 contact boundary for same-start correction supervision.

No collision provider, native solver, accepted state or future target is
serialized here. Frozen contact geometry is valid only at this cached seed.
"""
from dataclasses import fields
from types import SimpleNamespace as NS

from .cached_dynamics import cpu, device_values


def snapshot(scene, contact, mass_inverse, seed_velocity):
    candidates = scene.candidates
    soft = candidates.soft
    packet = dict(schema='a1_contact_correction_boundary_v43', world=scene.world,
        metadata={k:scene.metadata.get(k) for k in ('rigid_contact_increment_trust','friction_epsilon')
                  if k in scene.metadata},
        joint={k:cpu(getattr(scene.joint_spec,k)) for k in ('owners','drive_k','drive_d','enabled')},
        ports={k:cpu(getattr(soft.ports,k)) for k in ('owners','weights','rigid','local_points','body_mask')},
        soft={f.name:cpu(getattr(soft,f.name)) for f in fields(soft)
              if f.name not in ('ports','mesh_force_filter')},
        soft_material={k:cpu(getattr(candidates.soft_material,k)) for k in ('friction','stiffness')},
        contact={}, mass_inverse=cpu(mass_inverse), seed_velocity=cpu(seed_velocity))
    row_keys=('point','jacobian','raw_depth','force_eligible','normal_load','tangent_force','active')
    for key in ('soft_rows','rigid_rows'):
        if key in contact:packet['contact'][key]={k:cpu(contact[key][k]) for k in row_keys if k in contact[key]}
    if hasattr(candidates,'rigid'):
        packet['rigid']={k:cpu(getattr(candidates.rigid,k))
            for k in ('owners','points','offsets','normal','mu','material')}
    if hasattr(candidates,'self_contacts'):
        own=contact.get('self_rows',{}).get('evaluation_contacts',candidates.self_contacts)
        packet['self_contacts']=dict(ports={k:cpu(getattr(own.ports,k))
            for k in ('owners','weights','rigid','local_points','body_mask')},
            normal=cpu(own.normal),margin=cpu(own.margin),kind=cpu(own.kind))
    return packet


def restore(scene, packet):
    """Attach only frozen seed contact tensors to a cached scene."""
    if packet['schema']!='a1_contact_correction_boundary_v43':raise ValueError('Unknown contact cache')
    from .contact_ports import PointPorts
    from .soft_surface_ports import SoftSurfacePorts
    p=device_values(packet,scene.device)
    scene.world=p['world'];scene.metadata={**scene.metadata,**p['metadata']}
    scene.joint_spec=NS(**p['joint'])
    ports=PointPorts(**p['ports'])
    scene.candidates=NS(soft=SoftSurfacePorts(ports=ports,**p['soft']),soft_material=NS(**p['soft_material']))
    if 'rigid' in p:scene.candidates.rigid=NS(**p['rigid'])
    if 'self_contacts' in p:
        from .self_contact_rows import SelfPointContacts
        s=p['self_contacts']
        scene.candidates.self_contacts=SelfPointContacts(PointPorts(**s['ports']),s['normal'],s['margin'],s['kind'])
    return p['contact'],p['mass_inverse'],p['seed_velocity']


def conditioning(model, sample, device='cpu', *, current_encoding=False):
    """Prepare query/history with identified cached or current encoder weights."""
    import torch
    from .cached_dynamics import pack_graphs, encode
    from .temporal_dynamics import PREFIX
    frame = sample['frame']
    batch = pack_graphs([frame], device)
    if not current_encoding:
        return batch, sample['spatial_latent'].to(device), device_values(sample['history'], device)
    temporal = model.direct_response.temporal
    past = sample.get('context_frames')
    if past is None or temporal is None:
        raise ValueError('Current encoding requires raw causal contexts')
    past = past[-temporal.slots:]
    padding = temporal.slots-len(past)
    if any(f['provenance']['time_end'] > frame['provenance']['time_start']+1e-10 for f in past):
        raise ValueError('Future context is forbidden')
    with torch.no_grad():
        if past:
            context = pack_graphs(past, device, bucketed=True)
            z = temporal.project(encode(model, context))
            tokens = [z[:, context.offsets[i]:context.offsets[i+1]].clone() for i in range(len(past))]
            template = z.new_zeros(1, batch.scene.n, temporal.hidden)
        else:
            tokens = []
            template = next(temporal.parameters()).new_zeros(1, batch.scene.n, temporal.hidden)
        tokens = torch.stack([template]*padding+tokens, 2)
        age = tokens.new_tensor([[0.]*padding+[max(0., frame['provenance']['time_start']-f['provenance']['time_end']) for f in past]])
        valid = torch.tensor([[False]*padding+[True]*len(past)], device=device)
        history = {PREFIX+'tokens':tokens, PREFIX+'age':age, PREFIX+'valid':valid}
    return batch, None, history


def supervised_loss(model, sample, device='cpu',*,current_encoding=False,final_latent=None,return_fields=False,return_proposal=False,position_only_auxiliary=False,proposal_only=False):
    """Differentiate the runtime contact map against independent VBD labels.

    Cached spatial latents and past tokens require a frozen encoder and
    temporal model. With current_encoding, recompute both from raw causal
    contexts using current weights; gradients cross the current query only.
    """
    import torch
    from .cached_dynamics import pack_graphs,predict,move_proposal
    from .contact_response_trust import filter_fields_with_surface_residual
    from .direct_objective import DirectObjective
    from .multirate_objective import robust
    from .actuated_response import actuated_nodes
    from .data import State
    if not current_encoding and any(p.requires_grad for p in model.protected_response.hierarchy.parameters()):
        raise ValueError('Own-input latent supervision requires a frozen spatial encoder')
    spatial_parts=('adapter','strain_node_adapter','volume_node_adapter','volume_relation_adapter')
    for name in spatial_parts:
        module=getattr(model.direct_response,name,None)
        if not current_encoding and module is not None and any(p.requires_grad for p in module.parameters()):
            raise ValueError('Cached spatial latents require frozen input adapters: '+name)
    gain=getattr(model.direct_response,'strain_relation_gain',None)
    if not current_encoding and gain is not None and gain.requires_grad:raise ValueError('Cached latents require frozen strain relation gain')
    temporal=model.direct_response.temporal
    if not current_encoding and temporal is not None and any(p.requires_grad for p in temporal.parameters()):
        raise ValueError('Own-input history supervision requires frozen temporal weights')
    frame=sample['frame']
    kind=frame['provenance']['label_kind']
    if kind not in ('PURE_NATIVE_VBD_SAME_OWN_START','PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT') and not (
            proposal_only and kind=='CERTIFIED_NATIVE_INTERIOR_MATERIAL_OBSERVATIONS'):
        raise ValueError('Independent same-start VBD endpoints required')
    if final_latent is not None:
        allowed=('direct_response.surface_additive.','direct_response.surface_position.','direct_response.surface_velocity.')
        if current_encoding or any(p.requires_grad for n,p in model.named_parameters()
                if not n.startswith(allowed)):
            raise ValueError('Final-latent contact supervision requires frozen encoding and only declared post-encoding surface heads')
        batch=pack_graphs([frame],device);latent=None;history={}
        if model.config.get('direct_surface_coupling_causal_warmup',False):
            from .cached_dynamics import device_values
            if 'history' not in sample:
                raise ValueError('Causal coupling caches must retain their history validity')
            history=device_values(sample['history'],device)
    else:batch,latent,history=conditioning(model,sample,device,current_encoding=current_encoding)
    scene=batch.scene;dt=frame['dt']
    contact,inverse,seed_velocity=restore(scene,sample['contact_packet'])
    raw_prediction,delta,velocity=predict(model,batch,latent=latent,history=history,readout_contact=contact,final_latent=final_latent)
    independent_gain=(getattr(model.direct_response.surface_additive,'last_independent_gain',None)
                      if model.direct_response.surface_additive is not None else None)
    fields=torch.stack((delta,velocity*dt),-2)*scene.dof[None,:,None]
    expert_target=None
    if model.direct_response.grasp_slip_expert is not None:
        extra,expert_audit=model.direct_response.grasp_slip_expert(scene,batch.seed,batch.start,
            model.direct_response.last_latent,dt,contact,seed_velocity)
        fields=fields+extra
        if expert_audit is not None:expert_target=extra
        raw_x,raw_q=move_proposal(scene,batch.seed,fields[...,0,:],batch.motions[0])
        raw_endpoint=seed_velocity+fields[...,1,:]/dt
        raw_prediction=State(raw_x,raw_q,raw_endpoint[...,:3],raw_endpoint[...,3:])
    filtered,audit=filter_fields_with_surface_residual(scene,batch.seed,batch.start,fields,dt,contact,inverse,
        surface_residual=model.direct_response.last_surface_residual_fields,
        surface_contact_response=(model.direct_response.surface_additive if model.direct_response.surface_additive is not None and
            model.direct_response.surface_additive.last_contact_packet is not None else None),
        surface_residual_normal_authority=model.direct_response.surface_residual_normal_authority,
        surface_residual_mode=model.direct_response.surface_residual_contact_mode,
        surface_gap_tolerance=model.direct_response.surface_gap_tolerance,
        preserve_relative=True,allow_seed_slip_correction=model.direct_response.learned_slip_correction or expert_target is not None,
        seed_velocity=seed_velocity,correction_target_fields=expert_target,
        expert_object_motion=model.direct_response.grasp_slip_expert is not None and model.direct_response.grasp_slip_expert.mode=='center',
        complete_grasp_friction=model.direct_response.complete_grasp_friction,
        allow_surface_slip_correction=getattr(model.direct_response,'surface_learned_slip_correction',False) and model.direct_response.learned_slip_correction,
        allow_surface_normal_correction=getattr(model.direct_response,'surface_normal_correction',False) and model.direct_response.learned_slip_correction)
    x,q=move_proposal(scene,batch.seed,filtered[...,0,:],batch.motions[0])
    old=torch.cat((batch.seed.v,batch.seed.omega),-1)
    endpoint=torch.where(scene.dof[None].bool(),seed_velocity+filtered[...,1,:]/dt,old)
    predicted=State(x,q,endpoint[...,:3],endpoint[...,3:])
    if proposal_only:
        # Partial observations never authorize a full-state target loss.
        # Packing uses an explicitly declared seed placeholder; no target
        # field enters this production forward/contact composition.
        return dict(scene=scene,seed=batch.seed,start=batch.start,proposal=predicted,
            raw_proposal=raw_prediction,contact=contact,independent_gain=independent_gain,
            filtered_fields=filtered)
    objective=DirectObjective(scene,volume_worst_weight=1.,contact_slip_weight=1.,contact_retention_weight=.25)
    value,terms,_=objective(predicted,batch.target,{})
    soft=scene.candidates.soft;row=contact['soft_rows'];ports=soft.ports
    with torch.no_grad():
        teacher_point,teacher_j,teacher_depth=soft.geometry(batch.target,scene.body_com)
        teacher_j=ports.relative_jacobian(teacher_j)
        eligible=row.get('force_eligible',torch.ones_like(teacher_depth,dtype=torch.bool))
        active=eligible&(row['raw_depth']>1e-7)&(teacher_depth>1e-7)&actuated_nodes(scene)[ports.ids[:,0]][None]
        teacher_velocity=torch.cat((batch.target.v,batch.target.omega),-1)
        teacher_relative=torch.einsum('brsci,brsi->brc',teacher_j,teacher_velocity[:,ports.ids])
    own_j=ports.relative_jacobian(soft.geometry(predicted,scene.body_com)[1])
    relative=torch.einsum('brsci,brsi->brc',own_j,endpoint[:,ports.ids])
    error=relative-teacher_relative;normal=soft.normal.to(error)
    tangent=error-(error*normal).sum(-1,keepdim=True)*normal
    slip_velocity=(robust(tangent,.02).mean(-1)*active).sum()/active.sum().clamp_min(1)
    value=value+.5*slip_velocity
    terms['contact_tangent_velocity']=slip_velocity
    # A clipped wrong-sign proposal has zero tangential gradient through
    # the runtime map. Supervise its RAW teacher-relative tangent too, so
    # the learned readout can cross into the admissible corrective segment.
    # Targets remain genuine native motion, including physical sliding.
    raw_point,raw_j,_=soft.geometry(raw_prediction,scene.body_com)
    raw_delta=raw_point[:,:,1]-raw_point[:,:,0]-teacher_point[:,:,1]+teacher_point[:,:,0]
    raw_tangent=raw_delta-(raw_delta*normal).sum(-1,keepdim=True)*normal
    raw_pose_loss=(robust(raw_tangent,.0002).mean(-1)*active).sum()/active.sum().clamp_min(1)
    raw_endpoint=torch.cat((raw_prediction.v,raw_prediction.omega),-1)
    raw_relative=torch.einsum('brsci,brsi->brc',ports.relative_jacobian(raw_j),raw_endpoint[:,ports.ids])
    raw_error=raw_relative-teacher_relative
    raw_velocity_tangent=raw_error-(raw_error*normal).sum(-1,keepdim=True)*normal
    raw_velocity_loss=(robust(raw_velocity_tangent,.02).mean(-1)*active).sum()/active.sum().clamp_min(1)
    value=value+.5*raw_pose_loss+.25*raw_velocity_loss
    if (model.config.get('direct_surface_normal_correction',False)
            or model.config.get('direct_surface_residual_contact_authority',False)
            or model.config.get('direct_surface_additive_normal_targets',False)):
        surface=scene.kind[ports.ids.gather(1,ports.weights[:,1].argmax(-1)[:,None])[:,0]]==1
        normal_active=eligible&(row['raw_depth']>1e-7)&actuated_nodes(scene)[ports.ids[:,0]][None]&surface[None]
        pose_normal=(raw_delta*normal).sum(-1)
        velocity_normal=(raw_error*normal).sum(-1)
        pose_term=(robust(pose_normal,.0002)*normal_active).sum()/normal_active.sum().clamp_min(1)
        velocity_term=(robust(velocity_normal,.02)*normal_active).sum()/normal_active.sum().clamp_min(1)
        value=value+.25*pose_term+.1*velocity_term
        terms['raw_surface_contact_normal_position']=pose_term
        terms['raw_surface_contact_normal_velocity']=velocity_term
    if not position_only_auxiliary:
        consistency=objective.temporal_consistency(predicted,batch.target,batch.start,batch.start,dt)
        value=value+model.config.get('direct_temporal_consistency_weight',.25)*consistency
        terms['endpoint_quadrature_defect']=consistency
    body_weight=model.config.get('direct_surface_body_supervision_weight',0.)
    if body_weight:
        from .multirate_objective import rotation_error
        head=model.direct_response.surface_additive.body_contact
        selected=head.last_mask
        if selected is not None and bool(selected.any()):
            position=robust(predicted.x-batch.target.x,.00025).mean(-1)[selected].mean()
            rotation=robust(rotation_error(predicted.q,batch.target.q),.002).mean(-1)[selected].mean()
            speed=robust(predicted.v-batch.target.v,.02).mean(-1)[selected].mean()
            spin=robust(predicted.omega-batch.target.omega,.1).mean(-1)[selected].mean()
            value=value+body_weight*(position+.25*rotation+.5*speed+.125*spin)
            terms.update(coupled_body_position=position,coupled_body_rotation=rotation,
                         coupled_body_velocity=speed,coupled_body_angular_velocity=spin)
    terms['raw_contact_tangent_position']=raw_pose_loss
    terms['raw_contact_tangent_velocity']=raw_velocity_loss
    if model.config.get('direct_surface_contact_bounded_targets',False):
        from .surface_contact_targets import bounded_native_residual
        residual=model.direct_response.last_surface_residual_fields
        if residual is None:raise ValueError('Bounded contact targets require the separate surface residual')
        bounded,bounded_terms=bounded_native_residual(scene,batch.seed,batch.start,batch.target,dt,contact,
            inverse,seed_velocity,residual,fields-residual)
        terms.update(bounded_terms);terms['surface_contact_bounded_objective']=bounded
    if model.config.get('direct_surface_self_contact_weight',0.) and hasattr(scene.candidates,'self_contacts'):
        own=scene.candidates.self_contacts
        if len(own.kind):
            own_distance=own.geometry(predicted,scene.body_com,jacobian=False)[-1]
            with torch.no_grad():
                ref_distance=own.geometry(batch.target,scene.body_com,jacobian=False)[-1]
                near=ref_distance<2*own.margin[None]
            error=robust(own_distance-ref_distance,.0005)
            selected=error[near]
            term=(selected.mean()+selected.topk(max(1,(selected.numel()+99)//100)).values.mean()) if selected.numel() else error.sum()*0
            terms['self_contact_teacher_distance']=term
            value=value+model.config['direct_surface_self_contact_weight']*term
    if model.config.get('direct_surface_dynamics_weight',0.) and not position_only_auxiliary:
        excluded_nodes=None
        if model.config.get('direct_surface_dynamics_free_only',False):
            from .surface_dynamics_decoder import SurfaceDynamicsDecoder
            surface_ids=torch.where((scene.kind==1)&scene.movable)[0]
            protected=SurfaceDynamicsDecoder.contact_neighborhood(scene,batch.seed,contact,surface_ids,2)
            excluded_nodes=torch.zeros(scene.n,dtype=torch.bool,device=scene.device)
            excluded_nodes[surface_ids]=protected.any(0)
        dynamics,dynamics_terms=objective.surface_dynamics(predicted,batch.target,batch.start,dt,
            relative_membrane_rate=model.config.get('direct_surface_relative_membrane_rate',False),excluded_nodes=excluded_nodes)
        value=value+model.config['direct_surface_dynamics_weight']*dynamics
        terms.update(dynamics_terms)
    if model.config.get('direct_surface_increment_weight',0.):
        increment,increment_terms=objective.surface_increment(predicted,batch.target,batch.start,dt)
        value=value+model.config['direct_surface_increment_weight']*increment
        terms.update(increment_terms)
    if model.config.get('direct_surface_raw_position_weight',0.):
        raw=model.direct_response.last_surface_raw_delta
        if raw is None:raise ValueError('Raw surface supervision requires the declared coupled readout')
        ids=torch.where((scene.kind==1)&scene.movable)[0]
        if len(ids):
            raw_x,_=move_proposal(scene,batch.seed,raw,batch.motions[0])
            error=robust(raw_x[:,ids]-batch.target.x[:,ids],.001).mean(-1)
            raw_term=error.mean()+error.topk(max(1,(len(ids)+99)//100),dim=-1).values.mean()
            terms['surface_raw_position']=raw_term
            value=value+model.config['direct_surface_raw_position_weight']*raw_term
    expert=model.direct_response.grasp_slip_expert
    if expert is not None and expert.mode=='center':
        from . import math3d as so3
        ids,mapping,count,_=scene._slip_expert_plan
        group=mapping[ids];mass=scene.mass[ids]
        total=mass.new_zeros(count).index_add(0,group,mass).clamp_min(1e-30)
        def center(values):return values.new_zeros(1,count,3).index_add(1,group,values[:,ids]*mass[None,:,None])/total[None,:,None]
        material=ports.ids.gather(1,ports.weights[:,1].argmax(-1)[:,None])[:,0]
        row_group=mapping[material];owner=ports.ids[:,0];safe=row_group.clamp_min(0)
        with torch.no_grad():
            selected=active&(row_group[None]>=0)
            teacher_center=center(batch.target.x)[:,safe]
            teacher_local=so3.rotate(so3.conjugate(batch.target.q[:,owner]),teacher_center-batch.target.x[:,owner])
            teacher_rate=center(batch.target.v)[:,safe]-batch.target.v[:,owner]-torch.linalg.cross(
                batch.target.omega[:,owner],teacher_center-batch.target.x[:,owner])
            teacher_local_rate=so3.rotate(so3.conjugate(batch.target.q[:,owner]),teacher_rate)
        own_center=center(predicted.x)[:,safe]
        desired=predicted.x[:,owner]+so3.rotate(predicted.q[:,owner],teacher_local)
        position_error=own_center-desired
        own_rate=center(predicted.v)[:,safe]-predicted.v[:,owner]-torch.linalg.cross(
            predicted.omega[:,owner],own_center-predicted.x[:,owner])
        velocity_error=own_rate-so3.rotate(predicted.q[:,owner],teacher_local_rate)
        def tangent_loss(error,tolerance):
            tangent=error-(error*normal).sum(-1,keepdim=True)*normal
            return (robust(tangent,tolerance).mean(-1)*selected).sum()/selected.sum().clamp_min(1)
        position_loss=tangent_loss(position_error,.0002);velocity_loss=tangent_loss(velocity_error,.02)
        value=value+4*position_loss+2*velocity_loss
        terms['grasp_object_relative_position']=position_loss
        terms['grasp_object_relative_velocity']=velocity_loss
    coefficient_weight=model.config.get('direct_surface_coefficient_weight',0.)
    if coefficient_weight:
        from .material_coefficient_targets import inverse_targets
        batch.parent_prediction=raw_prediction
        targets=inverse_targets(model,batch,contact,retarget_body=model.config.get('direct_surface_coefficient_body_retarget',True),residual_base=True,history=history)
        logits=model.direct_response.last_surface_readout_logits[...,16:32]
        error=torch.nn.functional.smooth_l1_loss(logits,targets['logits'],reduction='none',beta=.05).mean(-1)
        valid=targets['valid']
        coefficient=error[valid].sum()/valid.sum().clamp_min(1)
        value=value+coefficient_weight*coefficient
        terms['surface_native_coefficient']=coefficient
        terms['surface_native_coefficient_coverage']=valid.to(error).mean()
    if return_fields or return_proposal:
        # Training-only preservation compares the actual deployed contact
        # map, rather than penalizing raw fields that the map may remove.
        audit=dict(audit or {})
        if return_fields:
            audit['filtered_fields']=filtered
        if return_proposal:
            audit.update(proposal=predicted, target=batch.target, scene=scene, seed=batch.seed, contact=contact,
                         independent_gain=independent_gain)
    return value,terms,audit
