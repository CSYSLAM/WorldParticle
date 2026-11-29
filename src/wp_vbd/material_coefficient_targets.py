"""Offline inverse of the surface residual chart for independent VBD labels.

This is training-target construction, never an inference solver. It uses
the fixed A1 seed and an explicit original neural readout, detached from
the target. During joint training that readout may evolve between updates;
the current decomposition is reused without another model or VBD call.
Rows outside the decoder envelope are reported/excluded, not clipped into
silently different labels. Actuated contact rings are separate anchors.
"""
import torch


def physical_basis(features,ids):
    activity=features.polar[:,ids,:3].norm(dim=-1).sum(-1)
    material=features.material_directions[:,ids]/activity.clamp_min(1e-6)[...,None,None]
    material=material/(material.square().sum(-1,keepdim=True)+1e-4).sqrt()
    polar=features.polar[:,ids]/(features.polar[:,ids].square().sum(-1,keepdim=True)+1e-10).sqrt()
    return torch.cat((polar,material),-2)


@torch.no_grad()
def inverse_targets(parent,batch,contact,*,retarget_body=True,residual_base=False,history=None,residual_contact_hops=None):
    """Call after predict; use a frozen parent or explicit current base.

    Retarget the tiny same-step native rigid-body displacement difference
    at active grasp ports so cloth need not repair a frozen robot's error.
    The source native trajectory itself remains immutable.
    """
    from .surface_dynamics_decoder import SurfaceDynamicsDecoder
    from .actuated_response import actuated_nodes
    scene=batch.scene;response=parent.direct_response;h=batch.frames[0]['dt']
    if not response.surface_motion_budget or response.surface_motion_version!=1:
        raise ValueError('Midpoint surface chart required')
    if response.surface_velocity_budget_factor!=1:
        raise ValueError('Use the unchanged parent surface envelope for coefficient targets')
    if response.surface_residual_endpoint and not residual_base:raise ValueError('Target construction needs the frozen original readout')
    if residual_base and not (response.surface_residual_endpoint and response.surface_integrated_residual and response.surface_residual_contact_authority):
        raise ValueError('Current-base targets require the integrated residual decomposition')
    if residual_base and response.surface_material_endpoint_filter:
        raise ValueError('Current-base inverse requires an unfiltered material chart')
    hops=response.surface_residual_contact_hops if residual_contact_hops is None else residual_contact_hops
    if not -1<=hops<=4:raise ValueError('Residual contact neighborhood must be -1 or 0..4')
    ids=torch.where((scene.kind==1)&scene.movable)[0]
    basis=physical_basis(batch.features,ids).to(batch.seed.x)
    inverse=torch.linalg.pinv(basis.transpose(-1,-2))
    seed=response.last_seed_velocity[:,ids,:3]
    base=(response.last_surface_original_velocity if residual_base else response.last_velocity)[:,ids,:3]
    raw_position=(response.last_surface_original_raw_delta if residual_base else response.last_surface_raw_delta)[:,ids,:3]
    gravity=scene.gravity.to(seed)
    if gravity.ndim==1:gravity=gravity[None,None].expand(len(seed),len(ids),-1)
    elif gravity.ndim==2:gravity=gravity[None,ids] if len(gravity)>1 else gravity[None].expand(len(seed),len(ids),-1)
    else:gravity=gravity[:,ids]
    impulse=gravity.norm(dim=-1,keepdim=True)*h
    change=(seed-batch.start.v[:,ids]).norm(dim=-1,keepdim=True)
    limit=response.surface_residual_endpoint_factor*(change+impulse+1e-6*scene.length/h)
    budget=response.surface_defect_factor*h*(change+impulse)
    target_x=batch.target.x[:,ids].clone();target_v=batch.target.v[:,ids].clone()
    body_delta=target_x.new_zeros(*target_x.shape)
    body_speed=target_v.new_zeros(*target_v.shape)
    if retarget_body:
        candidates=getattr(scene,'candidates',None)
        if candidates is not None and hasattr(candidates,'soft') and 'soft_rows' in contact:
            row=contact['soft_rows'];ports=candidates.soft.ports;owners=ports.ids[:,0]
            material=ports.ids.gather(1,ports.weights[:,1].argmax(-1)[:,None])[:,0]
            active=(row['raw_depth']>1e-7)&row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))&actuated_nodes(scene)[owners][None]
            # The fixed parent readout's physical pose is already published
            # by the caller as an explicit state, not a native future input.
            prediction=getattr(batch,'parent_prediction',None)
            if prediction is None:raise ValueError('Parent prediction required for moving-body-relative labels')
            for obj in torch.unique(scene.object_id[ids]).tolist():
                selected=active&(scene.object_id[material][None]==obj)&(scene.kind[material][None]==1)
                weight=selected.to(target_x);denominator=weight.sum(-1,keepdim=True).clamp_min(1)
                shift=((batch.target.x[:,owners]-prediction.x[:,owners])*weight[...,None]).sum(1)/denominator
                speed=((batch.target.v[:,owners]-prediction.v[:,owners])*weight[...,None]).sum(1)/denominator
                mask=scene.object_id[ids]==obj
                body_delta=torch.where(mask[None,:,None],shift[:,None,:],body_delta)
                body_speed=torch.where(mask[None,:,None],speed[:,None,:],body_speed)
            target_x-=body_delta;target_v-=body_speed
    wanted=target_v-seed;extra=wanted-base
    velocity_ratio=extra.square().sum(-1,keepdim=True)/limit.square().clamp_min(1e-30)
    raw_velocity=extra/(1-velocity_ratio).clamp_min(1e-12).sqrt()
    velocity=(inverse@(raw_velocity/limit)[...,None])[...,0]
    desired_defect=target_x-batch.seed.x[:,ids]-.5*h*wanted
    position_ratio=desired_defect.square().sum(-1,keepdim=True)/budget.square().clamp_min(1e-30)
    raw_defect=desired_defect/(1-position_ratio).clamp_min(1e-12).sqrt()
    position=(inverse@((raw_defect-raw_position+.5*h*base)/(.25*h*limit))[...,None])[...,0]
    confidence=velocity.new_ones(len(velocity),1,1)
    if getattr(response,'surface_causal_warmup',False):
        if history is None:raise ValueError('Pass explicit causal history; cached predict clears temporal_input')
        from .temporal_dynamics import PREFIX
        valid_history=history.get(PREFIX+'valid')
        confidence=(valid_history.to(velocity).mean(-1) if valid_history is not None else velocity.new_zeros(len(velocity)))[:,None,None]
        velocity=velocity/confidence.clamp_min(1e-12)
        position=position/confidence.clamp_min(1e-12)
    anchor=SurfaceDynamicsDecoder.contact_neighborhood(scene,batch.seed,contact,ids,2)
    trust=velocity.new_ones(velocity.shape[:-1])
    if hops>=0:
        protected,fringe=SurfaceDynamicsDecoder.contact_neighborhood(scene,batch.seed,contact,ids,hops,outer_ring=True)
        trust=torch.where(protected,0.,torch.where(fringe,.5,1.)).to(velocity)
        velocity=velocity/trust[...,None].clamp_min(1e-12)
        position=position/trust[...,None].clamp_min(1e-12)
        anchor=anchor|protected
    valid=(velocity_ratio[...,0]<1)&(position_ratio[...,0]<1)&(wanted.norm(dim=-1)<limit[...,0])&(velocity.abs().amax(-1)<.98)&(position.abs().amax(-1)<.98)&~anchor&(confidence[...,0]>0)&(trust>0)
    logits=torch.cat((torch.atanh(velocity.clamp(-.98,.98)),torch.atanh(position.clamp(-.98,.98))),-1)
    report=dict(movable_surface_nodes=len(ids),valid_free_nodes=int(valid.sum()),protected_anchor_nodes=int(anchor.sum()),
        excluded_free_nodes=int((~valid&~anchor).sum()),body_retarget=retarget_body,residual_contact_hops=hops,
        attenuated_fringe_nodes=int(((trust>0)&(trust<1)).sum()),
        maximum_body_translation_removed_m=float(body_delta.norm(dim=-1).max()),
        maximum_body_velocity_removed_m_s=float(body_speed.norm(dim=-1).max()))
    return dict(ids=ids,logits=logits.float(),valid=valid,anchor=anchor,
        target_position=target_x,target_velocity=target_v,
        velocity_mse_scale=(target_v-seed).square().mean().clamp_min(.02**2),
        position_mse_scale=(target_x-batch.seed.x[:,ids]).square().mean().clamp_min(.0001**2),report=report)
