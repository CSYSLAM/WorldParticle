"""Conservative CPU sphere-tree prefilter for the existing F64 AABB query.

The tree only removes spatially distant pairs before the original lower-bound
test. Physics, primitive ownership, filtering, port weights and path admission
remain with SelfContactQuery. Dense neighborhoods are processed in bounded
chunks and overflow still rejects the whole snapshot.
"""
import numpy as np
import torch

from .self_contact_geometry import vertex_face, edge_edge
from .self_contact_rows import safe_norm


def query_pairs(query, positions, kind, capacity):
    from scipy.spatial import cKDTree
    left = torch.arange(query.particle_count,device=positions.device)[:, None] if kind == 9 else query.edges
    right = query.triangles if kind == 9 else query.edges
    if not len(left) or not len(right):
        return torch.empty(0, 2, dtype=torch.long,device=positions.device)
    source, target = positions[left], positions[right]
    lower, upper = source.amin(1), source.amax(1)
    low, high = target.amin(1), target.amax(1)
    center_a, center_b = lower/2+upper/2, low/2+high/2
    # Enclose each ENTIRE AABB, including corners outside the primitive.
    # Primitive-only spheres would drop some harmless old AABB candidates
    # and would therefore change the neural relation snapshot.
    radius_a = safe_norm((upper-lower)/2)
    radius_b = safe_norm((high-low)/2)
    magnitude = float(positions.abs().max().clamp_min(1.))
    outward = 256*torch.finfo(positions.dtype).eps*(magnitude+query.query_radius+float(radius_b.max()))
    radius = query.query_radius+radius_a+radius_b.max()+outward
    if not bool(torch.isfinite(center_a).all() & torch.isfinite(center_b).all() & torch.isfinite(radius).all()):
        raise ValueError('Self-contact spatial query exceeded its finite arithmetic domain')
    # The conservative tree is host geometry indexing. Postfiltering, F64
    # feature geometry and all physics stay on the owning Torch device.
    tree = cKDTree(center_b.cpu().numpy(), compact_nodes=True, balanced_tree=True)
    host_centers=center_a.cpu().numpy();host_radii=radius.cpu().numpy()
    keys = query.filter_keys[0 if kind == 9 else 1]
    right_world = query.world[right[:, 0]]
    responsive=getattr(query,'responsive_particles',None)
    found = []
    for begin in range(0, len(left), query.chunk_size):
        end = min(begin+query.chunk_size, len(left))
        neighbors = tree.query_ball_point(host_centers[begin:end], host_radii[begin:end],
                                           eps=0., workers=1, return_sorted=True)
        sizes = np.fromiter(map(len, neighbors), dtype=np.int64, count=len(neighbors))
        count = int(sizes.sum())
        if not count:
            continue
        a = torch.from_numpy(np.repeat(np.arange(begin, end, dtype=np.int64), sizes)).to(positions.device)
        b = torch.as_tensor(np.concatenate(neighbors).astype(np.int64, copy=False), dtype=torch.long,device=positions.device)
        mask = (query.world[left[a, 0]] == right_world[b]) | (query.world[left[a, 0]] < 0) | (right_world[b] < 0)
        mask &= ~(left[a, :, None] == right[b, None, :]).any((-1, -2))
        if responsive is not None:
            mask &= responsive[left[a]].any(-1) | responsive[right[b]].any(-1)
        if kind == 10:
            mask &= a < b
        if len(keys):
            pair_ids = a*len(right)+b
            index = torch.searchsorted(keys, pair_ids).clamp_max(len(keys)-1)
            mask &= keys[index] != pair_ids
        a, b = a[mask], b[mask]
        # Retain exactly the old outward-rounded Euclidean AABB rule after
        # prefiltering; closest-point distance is not used to exclude pairs.
        gap = torch.maximum(low[b]-upper[a], lower[a]-high[b]).clamp_min(0.)
        scale = torch.maximum(source[a].abs().amax((1, 2)), target[b].abs().amax((1, 2))).clamp_min(1.)
        mask = safe_norm(gap) <= query.query_radius+128*torch.finfo(positions.dtype).eps*scale
        pairs = torch.stack((a[mask], b[mask]), -1)
        if query.rest_radius and len(pairs):
            owners = query._owners(kind, pairs)
            geometry = (vertex_face if kind == 9 else edge_edge)(query.rest[owners])
            pairs = pairs[geometry.distance >= query.rest_radius]
        capacity -= len(pairs)
        if capacity < 0:
            raise ValueError('Self-contact candidate capacity exceeded; no partial snapshot is admissible')
        found.append(pairs)
    return torch.cat(found) if found else torch.empty(0, 2, dtype=torch.long,device=positions.device)
