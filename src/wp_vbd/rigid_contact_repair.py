"""Bounded normal repair for rigid endpoint proposals on existing witnesses."""
import torch


def correct_overlap(scene, trial, contacts, overlap, bound, inverse_mass, *, maximum_travel, skeleton=None,
                    target_fraction=.8, selected_rows=None):
    """Distribute the separating displacement by each body's normal compliance."""
    if (not torch.is_grad_enabled() and trial.x.is_cuda and trial.x.dtype == torch.float64 and skeleton is not None and len(contacts.owners)):
        from .rigid_repair_warp import correct_overlap_cuda, warp_repair_enabled
        if warp_repair_enabled():
            return correct_overlap_cuda(scene, trial, contacts, overlap, bound, inverse_mass, maximum_travel=maximum_travel, skeleton=skeleton, target_fraction=target_fraction, selected_rows=selected_rows)
    from .rigid_contact_solver import move
    owners = contacts.owners
    if skeleton is None:
        skeleton = contacts.geometry(scene, trial)[2]
    lever = skeleton - trial.x[:, owners]
    normal = contacts.normal[None, :, None].expand_as(lever)
    side = (torch.arange(2, device=lever.device, dtype=lever.dtype) * 2.0 - 1.0)[None, None, :, None]
    jacobian = torch.cat((normal, torch.linalg.cross(lever, normal)), -1) * side
    direction = (inverse_mass[:, owners] @ jacobian[..., None])[..., 0]
    compliance = (jacobian * direction).sum((-1, -2))
    active = (overlap > bound) & (compliance > 1e-12) & (contacts.material > 0)
    if selected_rows is not None:
        active = active & selected_rows
    excess = torch.where(active, overlap - target_fraction * bound, 0.)
    correction = direction * (excess / compliance.clamp_min(1e-12))[..., None, None]
    update = trial.x.new_zeros(*trial.x.shape[:2], 6)
    update = update.index_add(1, owners.flatten(), correction.flatten(1, 2))
    participation = active[..., None] & (direction != 0.).any(-1)
    count = trial.x.new_zeros(trial.x.shape[:2]).index_add(
        1, owners.flatten(), participation.flatten(1, 2).to(trial.x.dtype))
    update = update / count.clamp_min(1.)[..., None]
    travel = update[..., :3].norm(dim=-1) + scene.body_radius * update[..., 3:].norm(dim=-1)
    scale = maximum_travel / travel.clamp_min(maximum_travel)
    return move(scene, trial, update, scale)


def repair_near_bound(scene, trial, contacts, geometry, overlap, bound, inverse_mass, tolerance):
    """Project the most violated witness when the original ray misses narrowly."""
    rows = torch.arange(len(contacts.owners), device=overlap.device)
    for sweeps in range(1, 5):
        selected = rows == (overlap - bound).argmax(-1, keepdim=True)
        trial = correct_overlap(scene, trial, contacts, overlap, bound, inverse_mass,
                                maximum_travel=.05 * tolerance, skeleton=geometry[2],
                                target_fraction=.999, selected_rows=selected)
        geometry = contacts.geometry(scene, trial)
        overlap = (geometry[-1] - contacts.physical_margin[None]).clamp_min(0.)
        if bool((overlap <= bound).all()):
            break
    return trial, geometry, overlap, sweeps


def relieve_supported_overlap(scene, trial, contacts, overlap, bound):
    """Separate a passive rigid support and the material already resting on it."""
    from .actuated_response import actuated_nodes
    from .data import State

    count = contacts.rigid_count
    if not count:
        return trial
    rigid = contacts.rigid
    up = -scene.gravity / scene.gravity.norm().clamp_min(1e-20)
    mobile = scene.movable[rigid.owners]
    slot = mobile[:, 1].long()
    owners = rigid.owners.gather(1, slot[:, None]).squeeze(1)
    alignment = (rigid.normal @ up) * (2*slot-1)
    passive = (mobile.sum(-1) == 1) & ~actuated_nodes(scene)[owners]
    supported = passive & (alignment > .95) & (rigid.material > 0)
    excess = overlap[:, :count] - bound[:, :count]
    height = torch.where(supported[None], excess.clamp_min(0.) / alignment.clamp_min(.95), 0.)
    rigid_shift = height.new_zeros(*trial.x.shape[:2]).scatter_reduce(
        1, owners[None].expand_as(height), height, reduce='amax').clamp_max(5e-5)

    # A common translation leaves an established upper contact and the
    # material's internal strain unchanged. Nearby padded rows carry no load.
    soft = contacts.soft
    groups = scene.material_object_index
    material = groups[soft.corners[:, 0]][None].expand(len(height), -1)
    carrier = soft.ports.owners[:, 0]
    soft_end = count + len(carrier)
    loaded = ((overlap[:, count:soft_end] > 0) & ((soft.normal @ up) > .95)[None] &
              (contacts.soft_material.stiffness > 0)[None])
    transfer = height.new_zeros(len(height), len(scene.material_object_keys)).scatter_reduce(
        1, material, rigid_shift[:, carrier]*loaded, reduce='amax')
    soft_shift = transfer[:, groups] * ((scene.kind < 2) & scene.movable)[None]
    shift = rigid_shift + soft_shift
    return State(trial.x + shift[..., None]*up, trial.q, trial.v, trial.omega, trial.history)

