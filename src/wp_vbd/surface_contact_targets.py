"""Training-only Native contact targets bounded in the existing row chart.

Bounds apply independently per row; overlapping rows need not admit one
exact coupled solution. No teacher or target construction runs at inference.
"""
import torch
from . import math3d as so3
from .actuated_response import actuated_nodes
from .contact_response_trust import filter_fields
from .multirate_objective import robust


def bounded_native_residual(scene,seed,start,target,dt,contact,inverse,seed_velocity,
                            residual,legacy_fields):
    soft=scene.candidates.soft;ports=soft.ports;row=contact['soft_rows']
    jac=ports.relative_jacobian(row['jacobian']).detach()
    normal=soft.normal.to(residual)
    with torch.no_grad():
        eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
        material=ports.ids.gather(1,ports.weights[:,1].argmax(-1)[:,None])[:,0]
        active=eligible&(row['raw_depth']>1e-7)&actuated_nodes(scene)[ports.ids[:,0]][None]&(scene.kind[material]==1)[None]
        base,_=filter_fields(scene,seed,start,legacy_fields,dt,contact,inverse,
            preserve_relative=True,allow_seed_slip_correction=True,seed_velocity=seed_velocity)
        base_movement=torch.einsum('brsci,brski->brkc',jac,base[:,ports.ids])
        previous=soft.geometry(start,scene.body_com,jacobian=False)[0]
        current=row.get('point')
        if current is None:current=soft.geometry(seed,scene.body_com,jacobian=False)[0]
        teacher_point,teacher_j,_=soft.geometry(target,scene.body_com)
        teacher_j=ports.relative_jacobian(teacher_j)
        teacher_v=torch.cat((target.v,target.omega),-1)
        surface=so3.rotate(start.q[:,ports.ids[:,0]],soft.body_local_velocity[None])*dt
        def motion(point,velocity_j,velocity):
            slip=point[:,:,1]-point[:,:,0]-previous[:,:,1]+previous[:,:,0]+surface
            endpoint=torch.einsum('brsci,brsi->brc',velocity_j,velocity[:,ports.ids])*dt+surface
            return torch.stack((slip,endpoint),-2)
        seed_motion=motion(current,jac,seed_velocity)
        teacher_motion=motion(teacher_point,teacher_j,teacher_v)
        normals=normal[None,:,None]
        tangent=seed_motion-(seed_motion*normals).sum(-1,keepdim=True)*normals
        length=tangent.norm(dim=-1);direction=-tangent/length.clamp_min(1e-30)[...,None]
        covector=torch.einsum('brkc,brsci->brksi',direction,jac)
        local_inverse=inverse.detach().to(residual)[:,ports.ids]
        support=torch.einsum('brksi,brsij,brksj->brk',covector,local_inverse,covector).clamp_min(0)
        capacity=(scene.candidates.soft_material.friction.to(residual)[None]*row['normal_load']-row['tangent_force'].norm(dim=-1)).clamp_min(0)*eligible
        allowance=torch.minimum(length,capacity[...,None]*dt**2/2*support)
        desired=teacher_motion-seed_motion-base_movement
        amount=(desired*direction).sum(-1).clamp_min(0)
        bounded=torch.minimum(amount,allowance)
        # Keep the seed's normal gap in this contact-compensation curriculum.
        # Natural Native sliding maps to partial/zero cancellation, not a weld.
        reference=direction*bounded[...,None]
        clipped=((amount>allowance+1e-10)&active[...,None]).sum()/active.sum().clamp_min(1)/2
    own=torch.einsum('brsci,brski->brkc',jac,residual[:,ports.ids])
    error=own-reference
    denominator=active.sum().clamp_min(1)
    pose=(robust(error[...,0,:],.0002).mean(-1)*active).sum()/denominator
    velocity=(robust(error[...,1,:]/dt,.02).mean(-1)*active).sum()/denominator
    return .25*pose+velocity,dict(surface_contact_bounded_pose=pose,surface_contact_bounded_velocity=velocity,
        surface_contact_target_clipped_fraction=clipped,surface_contact_target_active_rows=active.sum().to(pose),
        surface_contact_target_normal_max_m=(reference*normal[None,:,None]).sum(-1).abs().max() if reference.numel() else pose.detach()*0)
