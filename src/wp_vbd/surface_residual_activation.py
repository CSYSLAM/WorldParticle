"""Current-load activation for an optional learned free-drape correction.

Use the existing A1 ledger, never new contacts, state targets or a solver.
The parent material/contact response remains active in every regime.
"""
import torch


def free_drape_confidence(scene,contact,output_ids,like,*,version=1):
    if version not in (1,2):raise ValueError('Unknown free-drape activation version')
    from .actuated_response import actuated_nodes
    result=like.new_zeros(len(like),len(output_ids),1)
    candidates=getattr(scene,'candidates',None)
    while candidates is not None and not hasattr(candidates,'soft'):
        candidates=getattr(candidates,'base',None)
    if contact is None or 'soft_rows' not in contact or candidates is None or not hasattr(candidates,'soft'):
        return result
    # normal_context already prepared this immutable material grouping.
    _,mapping,count,_=scene._surface_residual_object_groups_scaled
    ports=candidates.soft.ports;row=contact['soft_rows']
    participants=(ports.weights[:,1]>1e-8)&(scene.kind[ports.ids]==1)&(ports.owners>=0)
    weights=ports.weights[:,1].to(like)*participants
    selected=weights.argmax(-1)
    owner=ports.ids.gather(1,selected[:,None])[:,0]
    groups=mapping[owner];valid=groups>=0
    eligible=row.get('force_eligible',torch.ones_like(row['normal_load'],dtype=torch.bool))
    passive=~actuated_nodes(scene)[ports.ids[:,0]]
    load=row['normal_load'].to(like).clamp_min(0)*eligible*passive[None]*valid[None]
    support=like.new_zeros(len(like),count).index_add(1,groups.clamp_min(0),load)
    object_groups=mapping[output_ids]
    mass=like.new_zeros(count).index_add(0,object_groups,scene.mass[output_ids].to(like).clamp_min(0))
    gravity=scene.gravity.to(like).norm(dim=-1).mean().clamp_min(1e-3)
    # Blend in only once passive support carries less than10% of weight.
    # This is a regime choice for the new expert, not a contact force law.
    u=(1-support/(.1*mass*gravity).clamp_min(1e-12)[None]).clamp(0,1)
    confidence=u.square()*(3-2*u)
    if version==2:
        # A seed can hover just above a table with zero current penalty
        # force. Keep the new expert off near that passive support too.
        # Current cached gaps/radii suffice; no collision query is added.
        tolerance=2*candidates.soft.radius.to(like).clamp_min(1e-6)
        near=((row['raw_depth'].to(like)+tolerance[None])/tolerance[None]).clamp(0,1)
        near=near.square()*(3-2*near)
        near=near*eligible*passive[None]*valid[None]
        proximity=like.new_zeros(len(like),count).index_add(1,groups.clamp_min(0),near)
        clear=(1-proximity.clamp(0,1))
        confidence=confidence*clear.square()*(3-2*clear)
    return confidence[:,object_groups,None]


def suspended_grasp_confidence(scene, contact, output_ids, start_x, *, lift_ratio=.8,
                               require_lift=True):
    """Activate an extra material field on sheets with opposing jaw loads."""
    from .actuated_response import actuated_nodes

    candidates = getattr(scene, 'candidates', None)
    while candidates is not None and not hasattr(candidates, 'soft'):
        candidates = getattr(candidates, 'base', None)
    if candidates is None or contact is None or 'soft_rows' not in contact:
        return start_x.new_zeros(len(start_x), len(output_ids), 1)

    _, mapping, count, radius = scene._surface_residual_object_groups_scaled
    groups = mapping[output_ids]
    gravity = scene.gravity.to(start_x)
    if gravity.ndim == 2:
        gravity = gravity.mean(0)
    gravity_norm = gravity.norm()
    soft = candidates.soft
    row = contact['soft_rows']
    ports = soft.ports
    participants = (ports.owners >= 0) & (scene.kind[ports.ids] == 1)
    weights = ports.weights[:, 1].to(start_x).clamp_min(0) * participants
    owner = ports.ids.gather(1, weights.argmax(-1, keepdim=True))[:, 0]
    row_group = mapping[owner].clamp_min(0)
    eligible = row.get('force_eligible', torch.ones_like(row['raw_depth'], dtype=torch.bool))
    active = eligible & (row['raw_depth'] > 1e-7) & actuated_nodes(scene)[ports.ids[:, 0]][None]
    load = row['normal_load'].to(start_x).clamp_min(0) * active * weights.sum(-1)[None]
    total = start_x.new_zeros(len(start_x), count).index_add(1, row_group, load)
    resultant = start_x.new_zeros(len(start_x), count, 3).index_add(
        1, row_group, load[..., None] * soft.normal.to(start_x)[None])
    mass = start_x.new_zeros(count).index_add(0, groups, scene.mass[output_ids].to(start_x))
    opposed_load = (total - resultant.norm(dim=-1)).clamp_min(0)
    grip = (opposed_load / (2 * mass * gravity_norm).clamp_min(1e-12)).clamp(0, 1)
    if not require_lift:
        return (grip.square() * (3 - 2 * grip))[:, groups, None] * (gravity_norm > 1e-6)
    up = -gravity / gravity_norm.clamp_min(1e-12)
    rise = ((start_x[:, output_ids] - scene.rest_x[output_ids]) * up).sum(-1)
    lift = start_x.new_full((len(start_x), count), float('inf')).scatter_reduce(
        1, groups[None].expand_as(rise), rise, 'amin')
    lift = ((lift / radius.to(lift) - lift_ratio) / .4).clamp(0, 1)
    confidence = lift.square() * (3 - 2 * lift) * grip.square() * (3 - 2 * grip)
    return confidence[:, groups, None] * (gravity_norm > 1e-6)
