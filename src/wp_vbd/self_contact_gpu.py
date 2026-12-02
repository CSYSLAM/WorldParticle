"""CUDA BVH prefilter for the complete F64 self-contact candidate set."""

import torch
import warp as wp

from .self_contact_geometry import edge_edge, vertex_face
from .self_contact_rows import safe_norm


@wp.kernel
def _overlap_keys(
    bvh: wp.uint64,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
    target_count: int,
    unordered: bool,
    keys: wp.array(dtype=wp.int64),
    count: wp.array(dtype=wp.int64),
):
    first = wp.tid()
    hits = wp.bvh_query_aabb(bvh, lower[first], upper[first])
    second = int(0)
    while wp.bvh_query_next(hits, second):
        if not unordered or first < second:
            slot = wp.atomic_add(count, 0, wp.int64(1))
            if slot < wp.int64(keys.shape[0]):
                keys[int(slot)] = wp.int64(first) * wp.int64(target_count) + wp.int64(second)


def _outward(bounds, direction):
    converted = bounds.float()
    return torch.nextafter(converted, torch.full_like(converted, direction))


class GpuBroadPhase:
    def __init__(self):
        self.trees = {}
        self.scratch_sizes = {}
        self.fallbacks = 0

    def _keys(self, positions, kind, low, high, lower, upper, query_radius, max_rows):
        # Use a common origin before quantization. Expand the query by more
        # than the F64 AABB test's rounding allowance and round every bound
        # outward in FP32, including the retained target boxes.
        origin = positions[0]
        slack = 512 * torch.finfo(positions.dtype).eps * positions.abs().amax().clamp_min(1.)
        expansion = query_radius + slack
        target_lo = _outward(low - origin - slack, -torch.inf)
        target_hi = _outward(high - origin + slack, torch.inf)
        source_lo = _outward(lower - origin - expansion, -torch.inf)
        source_hi = _outward(upper - origin + expansion, torch.inf)
        if not bool(torch.stack([torch.isfinite(value).all() for value in
                                 (target_lo, target_hi, source_lo, source_hi)]).all()):
            return None
        stream = wp.stream_from_torch(torch.cuda.current_stream(positions.device))
        with wp.ScopedStream(stream):
            if kind not in self.trees:
                # Keep the shared arrays alive and refit the same tree on
                # subsequent snapshots of this immutable primitive topology.
                target = (target_lo, target_hi)
                # A balanced tree keeps Warp's fixed traversal stack
                # bounded even when cloth folds cluster many primitives.
                tree = wp.Bvh(*(wp.from_torch(value, dtype=wp.vec3) for value in target), constructor='median')
                self.trees[kind] = tree, target
            else:
                tree, target = self.trees[kind]
                target[0].copy_(target_lo)
                target[1].copy_(target_hi)
                tree.refit()
            left_lo, left_hi = (wp.from_torch(value, dtype=wp.vec3) for value in (source_lo, source_hi))
            maximum = min(len(lower) * len(low), max(65536, 2 * max_rows))
            slots = min(maximum, self.scratch_sizes.get(kind, 262144))
            for _ in range(2):
                keys = torch.empty(slots, dtype=torch.long, device=positions.device)
                count = keys.new_zeros(1)
                wp.launch(_overlap_keys, dim=len(lower), inputs=(
                    tree.id, left_lo, left_hi, len(low), kind == 10, wp.from_torch(keys), wp.from_torch(count),
                ), device=stream.device, stream=stream)
                rows = int(count.item())
                if rows <= slots:
                    self.scratch_sizes[kind] = slots
                    return keys[:rows].sort().values
                if rows > maximum:
                    return None
                slots = min(maximum, max(rows, 2 * slots))
        raise RuntimeError('Self-contact BVH changed while querying one snapshot')

    def query(self, query, positions, kind, capacity, excluded_keys):
        left = torch.arange(query.particle_count, device=positions.device)[:, None] if kind == 9 else query.edges
        right = query.triangles if kind == 9 else query.edges
        if not len(left) or not len(right):
            return torch.empty(0, 2, dtype=torch.long, device=positions.device)
        source, target = positions[left], positions[right]
        lower, upper = source.amin(1), source.amax(1)
        low, high = target.amin(1), target.amax(1)
        keys = self._keys(positions, kind, low, high, lower, upper, query.query_radius, query.max_rows)
        if keys is None:
            # The broad prefilter's scratch limit is independent of the
            # actual admitted row capacity. Use the exact bounded tree path.
            from .self_contact_spatial import query_pairs
            self.fallbacks += 1
            return query_pairs(query, positions, kind, capacity, excluded_keys=excluded_keys)
        a, b = keys.div(len(right), rounding_mode='floor'), keys.remainder(len(right))
        world_a, world_b = query.world[left[a, 0]], query.world[right[b, 0]]
        mask = (world_a == world_b) | (world_a < 0) | (world_b < 0)
        mask &= ~(left[a, :, None] == right[b, None, :]).any((-1, -2))
        responsive = query.responsive_particles
        if responsive is not None:
            mask &= responsive[left[a]].any(-1) | responsive[right[b]].any(-1)
        if len(excluded_keys):
            index = torch.searchsorted(excluded_keys, keys).clamp_max(len(excluded_keys)-1)
            mask &= excluded_keys[index] != keys
        gap = torch.maximum(low[b]-upper[a], lower[a]-high[b]).clamp_min(0.)
        scale = torch.maximum(source[a].abs().amax((1, 2)), target[b].abs().amax((1, 2))).clamp_min(1.)
        mask &= safe_norm(gap) <= query.query_radius+128*torch.finfo(positions.dtype).eps*scale
        pairs = torch.stack((a, b), -1)[mask]
        if query.rest_radius and len(pairs):
            compute = vertex_face if kind == 9 else edge_edge
            geometry = compute(query.rest[query._owners(kind, pairs)])
            pairs = pairs[geometry.distance >= query.rest_radius]
        if len(pairs) > capacity:
            raise ValueError('Self-contact candidate capacity exceeded; no partial snapshot is admissible')
        return pairs
