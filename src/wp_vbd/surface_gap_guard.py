"""Bound additional surface penetration without prescribing slip or grasp.

This acts on the new neural increment only, after the unchanged legacy
map. Existing seed contacts/inverse masses are reused: no contact query,
force assembly, solve, pose attachment or accepted-state modification.
"""
import torch


def guard(scene,base,extra,contact,inverse,*,tolerance=.0015,sweeps=2):
    candidates=getattr(scene,'candidates',None)
    if candidates is None or not hasattr(candidates,'soft') or contact is None or 'soft_rows' not in contact:
        return extra,None
    soft=candidates.soft;ports=soft.ports
    if not len(ports.owners):return extra,None
    row=contact['soft_rows']
    with torch.no_grad():
        jac=ports.relative_jacobian(row['jacobian']).detach().to(extra)
        owners=ports.ids;normal=soft.normal.to(extra)
        eligible=row.get('force_eligible',torch.ones_like(row['raw_depth'],dtype=torch.bool))
        surface=((scene.kind[owners]==1)&(ports.weights[:,1]>1e-8)).any(-1)
        eligible=eligible&surface[None]
        local_inverse=inverse.detach().to(extra)[:,owners]
        direction=-normal[None,:,None].expand(len(extra),-1,extra.shape[-2],-1)
        covector=torch.einsum('brkc,brsci->brksi',direction,jac)
        response=torch.einsum('brsij,brksj->brksi',local_inverse,covector)
        diagonal=(covector*response).sum(-1).clamp_min(0)
        denominator=diagonal.sum(-1).clamp_min(1e-30)
    baseline=torch.einsum('brsci,brsi->brc',jac,base[:,owners,0])
    overlap=row['raw_depth']-soft.shape_margin-(baseline*normal[None]).sum(-1)
    # If the baseline is already deeper than the guard tolerance,
    # permit no further closing, while zero correction stays exact.
    # Retain the baseline derivative when the integration gate is trained.
    allowance=(tolerance-overlap).clamp_min(0)
    original=extra
    for _ in range(sweeps):
        movement=torch.einsum('brsci,brski->brkc',jac,extra[:,owners])
        closing=(movement*direction).sum(-1)
        violation=(closing-allowance[...,None]).clamp_min(0)
        active=eligible[...,None]&(violation>0)
        leverage=(diagonal/denominator[...,None]).sqrt()*active[...,None]
        degree=extra.new_zeros(len(extra),scene.n,extra.shape[-2]).index_add(
            1,owners.flatten(),leverage.transpose(2,3).flatten(1,2))
        damping=(leverage*degree[:,owners].transpose(2,3)).sum(-1).clamp_min(1)
        multiplier=violation/denominator/damping*active
        local=response*multiplier[...,None,None]
        correction=extra.new_zeros(extra.shape).index_add(1,owners.flatten(),local.transpose(2,3).flatten(1,2))
        extra=extra-correction
    return extra,dict(sweeps=sweeps,mode='learned_surface_gap_guard',tolerance_m=tolerance,
        protected_contact_rows=eligible.sum().detach(),
        maximum_removed_displacement_m=(original-extra)[...,0,:3].norm(dim=-1).amax().detach(),
        scope='Additional penetration only; tangential motion and opening learned from native data; linearized cached contacts, not a global no-penetration guarantee')
