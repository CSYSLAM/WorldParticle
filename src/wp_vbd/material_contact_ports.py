"""One GPU block correction on current weighted material contact points.

The network supplies slip fractions. Existing point Jacobians and physical
inverse mass blocks distribute the correction over real owners. No saved
grip pose, new collision query, force/Hessian assembly or VBD iteration.
"""
import torch
from . import math3d as so3
from .actuated_response import actuated_nodes


def block_projection(owners,jac,inverse,rhs,*,regularization=1e-6,return_multiplier=False,row_compliance=None):
    """Minimum-mass correction; geometry is frozen, rhs remains differentiable."""
    batch,rows,slots,coordinates,_=jac.shape;nodes=inverse.shape[1]
    with torch.no_grad():
        columns=(owners[:,:,None]*6+torch.arange(6,device=owners.device)[None,None]).reshape(rows,-1)
        matrix=jac.new_zeros(batch,rows,coordinates,nodes*6).scatter_add(-1,
            columns[None,:,None].expand(batch,-1,coordinates,-1),jac.transpose(2,3).flatten(-2))
        matrix=matrix.reshape(batch,rows*coordinates,nodes,6)
        response=torch.einsum('brni,bnij->brnj',matrix,inverse.detach().to(matrix))
        gram=torch.einsum('brni,bsni->brs',response,matrix)
        ridge=regularization*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
        gram=gram+ridge[:,None,None]*torch.eye(rows*coordinates,device=gram.device,dtype=gram.dtype)
        if row_compliance is not None:
            index=torch.arange(rows,device=gram.device)[:,None]*coordinates+torch.arange(coordinates,device=gram.device)[None]
            gram[:,index[:,:,None],index[:,None,:]]+=row_compliance.to(gram)
    multiplier=torch.linalg.solve_ex(gram,rhs.transpose(2,3).reshape(batch,rows*coordinates,-1),check_errors=False).result
    correction=-torch.einsum('brni,brk->bnki',response,multiplier)
    if return_multiplier:
        return correction,multiplier.reshape(batch,rows,coordinates,-1).transpose(2,3)
    return correction


def correct(scene,state,start,dt,fields,seed_velocity,contact,inverse,packet):
    candidates=getattr(scene,'candidates',None);ids=packet['output_ids']
    empty=fields.new_zeros(len(fields),len(ids),3)
    metadata=dict(gain=packet['gain'],ids=ids,proposal_velocity=seed_velocity+fields[:,:,1]/dt,
        proposal_motion=seed_velocity+fields[:,:,0]/dt,tangent=empty,motion_tangent=empty,
        context=None,composition='mapped_parent_then_weighted_port_block_then_existing_gap_guard')
    if candidates is None or not hasattr(candidates,'soft') or contact is None or 'soft_rows' not in contact:
        return torch.zeros_like(fields),metadata
    soft=candidates.soft;ports=soft.ports;row=contact['soft_rows']
    with torch.no_grad():
        weights=ports.weights[:,1].to(fields).clamp_min(0)*(ports.owners>=0)*(scene.kind[ports.ids]==1)
        eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
        active=eligible&(row['raw_depth']>1e-7)&(row['normal_load']>0)&(candidates.soft_material.friction>0)[None]
        active=active&actuated_nodes(scene)[ports.ids[:,0]][None]&(weights.sum(-1)>0)[None]
        # This compact GPU selection synchronizes its output count; no
        # physical state is copied to CPU and no active contact is truncated.
        selected=torch.where(active.any(0))[0]
    if not len(selected):return torch.zeros_like(fields),metadata
    with torch.no_grad():
        owners=ports.ids[selected];weights=weights[selected];active=active[:,selected]
        jac=ports.relative_jacobian(row['jacobian'])[:,selected].detach().to(fields)
        normal=soft.normal[selected].to(fields)
        previous=soft.geometry(start,scene.body_com,jacobian=False)[0][:,selected]
        current=row['point'][:,selected] if 'point' in row else soft.geometry(state,scene.body_com,jacobian=False)[0][:,selected]
        surface=so3.rotate(start.q[:,owners[:,0]],soft.body_local_velocity[selected][None])*dt
        motion=current[:,:,1]-current[:,:,0]-previous[:,:,1]+previous[:,:,0]+surface
        velocity=torch.einsum('brsci,brsi->brc',jac,seed_velocity.detach()[:,owners])*dt+surface
        seed=torch.stack((motion,velocity),-2)
    movement=torch.einsum('brsci,brski->brkc',jac,fields[:,owners])
    full=movement+seed
    def finish(correction,tangent,normal_scale,solves):
        limit=dt*packet['cap'][:,:,None]
        ratio=(limit/correction[:,ids,:,:3].norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_max(1.)
        scale=ratio.amin((1,2,3));correction=correction*scale[:,None,None,None]
        with torch.no_grad():
            weight=weights[None]*active[...,None]
            denominator=fields.new_zeros(len(fields),scene.n).index_add(1,owners.flatten(),weight.flatten(1,2))
            observed=fields.new_zeros(len(fields),scene.n,2,3).index_add(1,owners.flatten(),
                ((tangent/dt)[:,:,None]*weight[...,None,None]).flatten(1,2))
            observed=observed/denominator.clamp_min(1e-30)[...,None,None]
        metadata.update(tangent=observed[:,ids,1],motion_tangent=observed[:,ids,0],
            active_rows=len(selected),block_regularization=1e-6,budget_scale=scale.detach(),
            normal_response=normal_scale is not None,normal_impulse_budget_scale=normal_scale,
            normal_response_version=packet.get('normal_version',1),port_version=packet.get('port_version',1),
            small_block_solves=solves,control_count_synchronization=True,new_force_or_hessian_assemblies=0,vbd_iterations=0)
        return correction,metadata
    if packet.get('port_version',1)==2:
        # A tangent impulse has two constraints. The former 3D block also
        # forced its normal motion to zero at EVERY redundant weighted
        # point. Those extra constraints can stretch a healthy triangle.
        # Retract N-only increments first, then solve only the tangent
        # plane. The existing gap guard handles their finite coupling;
        # this one pass is not an exact coupled Coulomb solve.
        normal_jac=(jac*normal[None,:,None,:,None]).sum(-2,keepdim=True)
        normal_motion=(movement*normal[None,:,None]).sum(-1)
        normal_error=normal_motion-normal_motion.clamp(-1e-7,1e-7)
        normal_rhs=normal_error[...,None]
        gain_normal=packet.get('normal_gain');normal_scale=None
        if gain_normal is not None:
            if packet.get('normal_version',1)!=3:raise ValueError('Separated tangent ports require opening-only normal compensation')
            node=fields.new_zeros(len(fields),scene.n).index_copy(1,ids,gain_normal[...,0])
            gain_normal=(node[:,owners]*weights[None]).sum(-1)/weights.sum(-1).clamp_min(1e-30)[None]
            opening=(seed*normal[None,:,None]).sum(-1).clamp_min(0)
            normal_rhs=torch.cat((normal_rhs,(gain_normal[...,None]*opening)[...,None]),-2)
        normal_all,multiplier=block_projection(owners,normal_jac*active[...,None,None,None],inverse,
            normal_rhs*active[...,None,None],return_multiplier=True)
        normal_correction=normal_all[:,:,:2]
        if gain_normal is not None:
            usage=multiplier[:,:,2:].abs().sum((-1,-2))
            budget=row['normal_load'][:,selected].to(fields).clamp_min(0)*dt**2
            ratio=torch.where(usage<=budget,torch.ones_like(usage),budget/usage.clamp_min(1e-30))
            normal_scale=ratio.amin(-1)
            normal_correction=normal_correction+normal_all[:,:,2:]*normal_scale[:,None,None,None]
        full=full+torch.einsum('brsci,brski->brkc',jac,normal_correction[:,owners])
        tangent=full-(full*normal[None,:,None]).sum(-1,keepdim=True)*normal[None,:,None]
        node=fields.new_zeros(len(fields),scene.n).index_copy(1,ids,packet['gain'][...,0])
        gain=(node[:,owners]*weights[None]).sum(-1)/weights.sum(-1).clamp_min(1e-30)[None]
        with torch.no_grad():
            axis=torch.nn.functional.one_hot(normal.abs().argmin(-1),3).to(normal)
            first=torch.linalg.cross(normal,axis);first=first/first.norm(dim=-1,keepdim=True).clamp_min(1e-30)
            basis=torch.stack((first,torch.linalg.cross(normal,first)),-2)
            tangent_jac=torch.einsum('rcd,brsdi->brsci',basis,jac)
        tangent_rhs=torch.einsum('rcd,brkd->brkc',basis,gain[...,None,None]*tangent)
        correction=block_projection(owners,tangent_jac*active[...,None,None,None],inverse,
            tangent_rhs*active[...,None,None])+normal_correction
        metadata.update(tangent_constraint_coordinates=2,
            normal_trust_policy='single_normal_then_tangent_pass_and_existing_gap_guard',
            total_coulomb_cone_certified=False)
        return finish(correction,tangent,normal_scale,2)
    normal_gain=None;normal_scale=None;normal_correction=None
    if packet.get('normal_gain') is not None:
        node_normal=fields.new_zeros(len(fields),scene.n).index_copy(1,ids,packet['normal_gain'][...,0])
        normal_gain=(node_normal[:,owners]*weights[None]).sum(-1)/weights.sum(-1).clamp_min(1e-30)[None]
        if packet.get('normal_version',1)>=2:
            # Normal impulses should not also enforce an artificial
            # zero tangential displacement at every redundant contact.
            normal_jac=(jac*normal[None,:,None,:,None]).sum(-2,keepdim=True)
            seed_normal=(seed*normal[None,:,None]).sum(-1)
            if packet.get('normal_version',1)>=3:seed_normal=seed_normal.clamp_min(0)
            normal_rhs=(normal_gain[...,None]*seed_normal)[...,None]
            normal_correction,multiplier=block_projection(owners,
                normal_jac*active[...,None,None,None],inverse,normal_rhs*active[...,None,None],
                return_multiplier=True)
            usage=multiplier.abs().sum((-1,-2));budget=row['normal_load'][:,selected].to(fields).clamp_min(0)*dt**2
            ratio=torch.where(usage<=budget,torch.ones_like(usage),budget/usage.clamp_min(1e-30))
            normal_scale=ratio.amin(-1)
            normal_correction=normal_correction*normal_scale[:,None,None,None]
            full=full+torch.einsum('brsci,brski->brkc',jac,normal_correction[:,owners])
    tangent=full-(full*normal[None,:,None]).sum(-1,keepdim=True)*normal[None,:,None]
    node_gain=fields.new_zeros(len(fields),scene.n).index_copy(1,ids,packet['gain'][...,0])
    gain=(node_gain[:,owners]*weights[None]).sum(-1)/weights.sum(-1).clamp_min(1e-30)[None]
    # Keep A1's current normal motion. This is the preexisting N-only
    # normal trust at CONTACT POINTS, not a freeze of triangle vertices.
    normal_motion=(movement*normal[None,:,None]).sum(-1)
    normal_error=normal_motion-normal_motion.clamp(-1e-7,1e-7)
    rhs=(gain[...,None,None]*tangent+normal_error[...,None]*normal[None,:,None])*active[...,None,None]
    if normal_gain is not None and packet.get('normal_version',1)==1:
        # Learn the A1 normal-transport defect separately from bulk material
        # motion. The same fraction acts on actual motion and endpoint speed.
        normal_rhs=(normal_gain[...,None]*(seed*normal[None,:,None]).sum(-1))[...,None]*normal[None,:,None]
        combined=torch.cat((rhs,normal_rhs*active[...,None,None]),-2)
        all_corrections,multiplier=block_projection(owners,jac*active[...,None,None,None],inverse,
                                                   combined,return_multiplier=True)
        additional=all_corrections[:,:,2:]
        # Bound the additional estimated impulse using the current seed
        # normal load; both endpoint fields share one budget. This is not
        # a proof of a full implicit Coulomb-cone/contact-force decomposition.
        usage=multiplier[:,:,2:].norm(dim=-1).sum(-1)
        budget=row['normal_load'][:,selected].to(fields).clamp_min(0)*dt**2
        ratio=torch.where(usage<=budget,torch.ones_like(usage),budget/usage.clamp_min(1e-30))
        normal_scale=ratio.amin(-1)
        correction=all_corrections[:,:,:2]+normal_scale[:,None,None,None]*additional
    else:
        compliance=None
        if packet.get('port_version',1)==3:
            # Finite physical contact stiffness replaces the artificial
            # infinitely stiff zero-normal constraint in the tangent block.
            # h^2*k has mass units, consistent with J*M^-1*J^T.
            stiffness=candidates.soft_material.stiffness[selected].to(fields).clamp_min(1e-30)
            compliance=(normal[:,:,None]*normal[:,None,:]/(dt**2*stiffness)[:,None,None])[None]
            metadata.update(normal_constraint='finite_native_contact_spring',total_coulomb_cone_certified=False)
        correction=block_projection(owners,jac*active[...,None,None,None],inverse,rhs,row_compliance=compliance)
        if normal_correction is not None:correction=correction+normal_correction
    return finish(correction,tangent,normal_scale,2 if normal_correction is not None else 1)
