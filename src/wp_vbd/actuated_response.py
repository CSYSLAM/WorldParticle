"""Cached actuation ownership and A1-compliance trust for neural corrections."""
import torch


def actuated_nodes(scene):
    spec=getattr(scene,'joint_spec',None)
    if spec is None:return torch.zeros(scene.n,dtype=torch.bool,device=scene.device)
    tensors=(spec.owners,spec.drive_k,spec.drive_d,spec.enabled,scene.body)
    key=tuple((id(t),t._version) for t in tensors)
    if getattr(scene,'_direct_actuation_key',None)==key:return scene._direct_actuation_mask
    # Asset preprocessing only; no per-step CPU routing or tensor readback.
    owners=spec.owners.detach().cpu().tolist()
    active=(spec.enabled&((spec.drive_k>0).any(-1)|(spec.drive_d>0).any(-1))).cpu().tolist()
    body=scene.body.cpu().tolist();parents=list(range(scene.n))
    world=getattr(scene,'world',scene.n-1)
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    for a,b in owners:
        # A common world anchor does not transmit actuation between assets.
        if a!=world and b!=world:parents[root(b)]=root(a)
    driven={root(b) for (a,b),enabled in zip(owners,active) if enabled and b!=world}
    mask=torch.tensor([bool(body[i] and i!=world and root(i) in driven) for i in range(scene.n)],
                      dtype=torch.bool,device=scene.device)
    scene._direct_actuation_key=key;scene._direct_actuation_mask=mask
    return mask


def trusted_response(scene,state,value,dt,seed_inverse):
    """D_A1 M/h² damps stiff driven directions; free assets keep their field.

    This uses the already computed A1 local inverse. It neither reassembles
    H nor solves an articulation or contact system. Passive materials and
    free rigid bodies are not identified as actuated by their object type.
    """
    from . import math3d as so3
    with torch.no_grad():
        rotation=so3.matrix(state.q)
        inertia=rotation@scene.inertia@rotation.transpose(-1,-2)
    force=scene.mass[None,:,None]*value[...,:3]/dt**2
    torque=(inertia@value[...,3:,None])[...,0]/dt**2
    filtered=(seed_inverse.detach().to(value)@torch.cat((force,torque),-1)[...,None])[...,0]
    return torch.where(actuated_nodes(scene)[None,:,None],filtered,value)


def material_boundary_nodes(scene,contact,like,*,minimum_depth=1e-7):
    """Real material owners touched by an active actuated-body contact.

    This masks ONLY a learned material correction. It never changes physical
    DOFs, state, contact forces or A1's sliding/release motion. World and free
    support bodies are not anchors. Interpolated ports retain real owners.
    """
    result=torch.zeros(len(like),scene.n,device=like.device,dtype=torch.int32)
    c=getattr(scene,'candidates',None)
    while c is not None and not hasattr(c,'soft'):c=getattr(c,'base',None)
    if c is None or contact is None or 'soft_rows' not in contact:return result.bool()
    ports=c.soft.ports
    if not len(ports.owners):return result.bool()
    row=contact['soft_rows'];depth=row['raw_depth']
    eligible=row.get('force_eligible',torch.ones_like(depth,dtype=torch.bool)).bool()
    active=eligible&(depth>minimum_depth)&actuated_nodes(scene)[ports.ids[:,0]][None]
    participants=(ports.weights[:,1]>1e-8)&(ports.owners>=0)&~scene.body[ports.ids]
    result.index_add_(1,ports.ids.flatten(),(active[...,None]&participants[None]).flatten(1,2).to(torch.int32))
    return result>0
