"""Local position impulses on separate triangles driven into contact."""

import torch


def separating_axes(triangles):
    edges = torch.roll(triangles, -1, dims=2) - triangles
    first, second = edges.unbind(1)
    normals = torch.linalg.cross(edges[:, :, 0], edges[:, :, 1], dim=-1)
    crossings = torch.linalg.cross(first[:, :, None], second[:, None, :], dim=-1).flatten(1, 2)
    # In-plane axes also separate disjoint coplanar triangle pairs.
    planar = torch.linalg.cross(normals[:, :, None], edges, dim=-1).flatten(1, 2)
    raw = torch.cat((normals, crossings, planar), dim=1)
    return torch.nn.functional.normalize(raw, dim=-1)


def projection_step(points, owners, axes, positive_before, inverse_mass, gap):
    coordinates = torch.einsum('nac,ntvc->natv', axes, points[owners])
    front, back = coordinates.unbind(2)
    front_extent, front_index = front.max(-1)
    back_extent, back_index = back.min(-1)
    separation = back_extent - front_extent
    additions = (gap - separation).clamp_min(0.)
    a = owners[:, 0].gather(1, front_index)
    b = owners[:, 1].gather(1, back_index)
    total_mobility = inverse_mass[a] + inverse_mass[b]
    metric = (additions.square() / total_mobility.clamp_min(1e-20)).masked_fill(
        ~positive_before | (total_mobility == 0.), torch.inf)
    score, selected = metric.min(-1)
    row = torch.arange(len(owners), device=points.device)
    length = additions[row, selected].masked_fill(~torch.isfinite(score), 0.)
    first, second = a[row, selected], b[row, selected]
    impulse = length[:, None] * axes[row, selected] / total_mobility[row, selected, None].clamp_min(1e-20)
    ids = torch.cat((first, second))
    shift = torch.cat((-inverse_mass[first, None] * impulse, inverse_mass[second, None] * impulse))
    count = points.new_zeros(len(points)).index_add(0, ids, (shift.norm(dim=-1) > 0.).to(points))
    return points + .85 * torch.zeros_like(points).index_add(0, ids, shift) / count.clamp_min(1.)[:, None]


def bounded_separation(guard, reference, candidate, inverse_mass, maximum_shift, *, passes,
                       native_float32=True, allow_shallow_overlap=False, refits=2, warp_projection=False):
    current = candidate
    for _ in range(refits):
        peers = guard._checked_peers(current, native_float32)
        first = torch.where(peers >= 0)[0]
        if not 0 < len(first) <= 96:
            return current
        owners = guard.faces[torch.stack((first, peers[first]), dim=-1)]
        before = reference[owners]
        axes = separating_axes(before)
        axes = torch.cat((axes, -axes), dim=1)
        front, back = torch.einsum('nac,ntvc->natv', axes, before).unbind(2)
        separation_before = back.amin(-1) - front.amax(-1)
        positive_before = separation_before > 1e-8
        if allow_shallow_overlap:
            # An accepted pose can already contain a shallow overlap. Retain
            # the least-overlapping incoming direction for that pair, without
            # using a direction invented by the rejected pose.
            prior = separation_before.masked_fill(axes.square().sum(-1) < .5, -torch.inf)
            distance, axis = prior.max(-1, keepdim=True)
            eligible = ~positive_before.any(-1, keepdim=True) & (distance >= -guard.maximum_depth)
            positive_before = positive_before | torch.zeros_like(positive_before).scatter(1, axis, eligible)
        if warp_projection and current.is_cuda:
            from .shell_crossing_separation_gpu import project

            current = project(current, candidate, owners, axes, positive_before, inverse_mass,
                              2e-5, maximum_shift, passes)
        else:
            for _ in range(passes):
                current = projection_step(current, owners, axes, positive_before, inverse_mass, gap=2e-5)
                shift = current - candidate
                factor = (maximum_shift / shift.norm(dim=-1, keepdim=True).clamp_min(1e-20)).clamp_max(1.)
                current = candidate + shift * factor
    return current
