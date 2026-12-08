"""Material-patch mobility for driven shell friction."""

import torch


def _transport_map(scene, count, spread):
    cached = getattr(scene, '_shell_tangent_transport_map', None)
    key = count, spread, getattr(scene, 'static_geometry_generation', 0)
    if cached is not None and cached[0] == key:
        return cached[1:]
    faces = scene.triangles
    links = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    links = torch.cat((links, links.flip(1))).unique(dim=0)
    if bool((links >= count).any()) or not bool(scene.movable[:count].all()):
        raise ValueError('Patch mobility requires a contiguous, free shell')
    sender, receiver = links.unbind(-1)
    degree = torch.bincount(receiver, minlength=count)
    weight = spread / degree[receiver].to(scene.rest_x)
    diagonal = 1. - spread * (degree > 0).to(scene.rest_x)
    scene._shell_tangent_transport_map = key, sender, receiver, weight, diagonal
    return sender, receiver, weight, diagonal


def patch_friction_change(scene, ids, rows, target, bound, spread, solve_impulse):
    """Solve in the same contact coordinates with spatially distributed mobility."""
    count = scene.metadata['particle_count']
    sender, receiver, weight, diagonal = _transport_map(scene, count, spread)
    particle = ids < count
    local_ids = ids.clamp_max(count - 1)
    sources = rows[..., :3] * particle[None, :, :, None]
    indices = local_ids[None, :, :, None].expand(*sources.shape)
    jacobian = rows.new_zeros(len(rows), rows.shape[1], count, 3).scatter_add(2, indices, sources)

    # Use the transpose map for impulses and the forward map for velocity.
    # This keeps the effective contact mass symmetric and includes the
    # response of adjacent material in the Coulomb solve itself.
    local = (jacobian * diagonal[:, None]).index_add(2, sender, jacobian[:, :, receiver] * weight[:, None])
    mobility = local / scene.mass[:count, None].clamp_min(1e-20)
    gram = torch.einsum('brik,bsik->brs', local, mobility)
    impulse = solve_impulse(gram, target, bound)
    velocity = torch.einsum('brik,br->bik', mobility, impulse)
    return (velocity * diagonal[:, None]).index_add(1, receiver, velocity[:, sender] * weight[:, None])


def paired_jaw_traction(scene, state, ids, rows, bound, carrier_speed, opposed, weights, blend, solve_impulse):
    """Distribute opposing traction over a shared, already loaded material patch."""
    count = scene.metadata['particle_count']
    corners = ids[:, 1:].clamp_max(count - 1)
    rest = (scene.rest_x[corners] * weights[..., None]).sum(1)
    current = (state.x[:, corners] * weights[..., None]).sum(2)
    rest_distance = torch.cdist(rest[None], rest[None])
    current_distance = torch.cdist(current, current)
    shared = (corners[:, None, :, None] == corners[None, :, None, :])
    shared = (shared & (weights[:, None, :, None] > 0.) & (weights[None, :, None, :] > 0.)).sum((2, 3))
    compatible = opposed & (shared >= 2) & (rest_distance >= .0005) & (rest_distance <= .014)
    active = (bound[:, :, None] > 0.) & (bound[:, None, :] > 0.) & compatible
    stretch = current_distance / rest_distance.clamp_min(.0005)
    active = active & (stretch > 1.12)
    distance = rest_distance.expand_as(stretch).masked_fill(~active, torch.inf)
    nearest = distance.argmin(-1)
    fraction = blend * ((stretch.gather(-1, nearest[..., None]) - 1.12) / .18).clamp(0., 1.)
    fraction = fraction * active.any(-1, keepdim=True)
    if not bool(fraction.any()):
        return None

    index = corners[None, ..., None].expand(len(rows), -1, -1, 1)
    patch = rows.new_zeros(len(rows), rows.shape[1], count).scatter_add(
        2, index[..., 0], weights[None].expand(len(rows), -1, -1))
    batch = torch.arange(len(rows), device=rows.device)[:, None]
    patch = patch.lerp(patch[batch, nearest], fraction)
    axis = rows[..., 0, :3]
    jacobian = -(axis[..., None, :] * patch[:, :, None, :, None]).flatten(1, 2)
    rigid = torch.cat((state.v, state.omega), -1)[:, ids[:, 0]]
    driven_rate = (rows[..., 0, :] * rigid[:, :, None]).sum(-1)
    target = (carrier_speed - driven_rate).flatten(1) - torch.einsum(
        'brnk,bnk->br', jacobian, state.v[:, :count])
    inverse_mass = scene.movable[:count] / scene.mass[:count].clamp_min(1e-20)
    mobility = jacobian * inverse_mass[:, None]
    gram = torch.einsum('brnk,bsnk->brs', jacobian, mobility)
    impulse = solve_impulse(gram, target, bound)
    scene.metadata['paired_shell_traction_intervals'] = scene.metadata.get('paired_shell_traction_intervals', 0) + 1
    return torch.einsum('brnk,br->bnk', mobility, impulse)
