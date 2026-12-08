"""CUDA BVH prefilter for the complete F64 self-contact candidate set."""

import torch
import warp as wp

from .self_contact_geometry import edge_edge, vertex_face
from .self_contact_query import SelfContactCapacityError
from .self_contact_rows import safe_norm


@wp.kernel
def _overlap_keys(
    bvh: wp.uint64,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
    source: wp.array2d(dtype=wp.int64),
    target: wp.array2d(dtype=wp.int64),
    worlds: wp.array(dtype=wp.int64),
    excluded: wp.array(dtype=wp.int64),
    target_count: int,
    unordered: bool,
    keys: wp.array(dtype=wp.int64),
    count: wp.array(dtype=wp.int64),
):
    first = wp.tid()
    hits = wp.bvh_query_aabb(bvh, lower[first], upper[first])
    second = int(0)
    while wp.bvh_query_next(hits, second):
        if unordered and first >= second:
            continue
        source_world = worlds[source[first, 0]]
        target_world = worlds[target[second, 0]]
        if source_world >= wp.int64(0) and target_world >= wp.int64(0) and source_world != target_world:
            continue
        shared = bool(False)
        for a in range(source.shape[1]):
            for b in range(target.shape[1]):
                shared = shared or source[first, a] == target[second, b]
        if shared:
            continue
        key = wp.int64(first) * wp.int64(target_count) + wp.int64(second)
        lo = int(0)
        hi = excluded.shape[0]
        while lo < hi:
            middle = (lo + hi) // 2
            if excluded[middle] < key:
                lo = middle + 1
            else:
                hi = middle
        if lo < excluded.shape[0] and excluded[lo] == key:
            continue
        slot = wp.atomic_add(count, 0, wp.int64(1))
        if slot < wp.int64(keys.shape[0]):
            keys[int(slot)] = key


def _outward(bounds, direction):
    converted = bounds.float()
    return torch.nextafter(converted, torch.full_like(converted, direction))


class GpuBroadPhase:
    guard_only_motion_radius = False

    def __init__(self):
        self.trees = {}
        self.scratch_sizes = {}
        self.fallbacks = 0

    def _keys(self, query, positions, kind, left, right, low, high, lower, upper, excluded_keys):
        # Use a common origin before quantization. Expand the query by more
        # than the F64 AABB test's rounding allowance and round every bound
        # outward in FP32, including the retained target boxes.
        origin = positions[0]
        slack = 512 * torch.finfo(positions.dtype).eps * positions.abs().amax().clamp_min(1.)
        expansion = query.query_radius + slack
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
            connectivity = tuple(wp.from_torch(value) for value in (left, right, query.world, excluded_keys))
            maximum = min(len(lower) * len(low), max(65536, 2 * query.max_rows))
            slots = min(maximum, self.scratch_sizes.get(kind, 262144))
            for _ in range(2):
                keys = torch.empty(slots, dtype=torch.long, device=positions.device)
                count = keys.new_zeros(1)
                wp.launch(_overlap_keys, dim=len(lower), inputs=(
                    tree.id, left_lo, left_hi, *connectivity, len(low), kind == 10,
                    wp.from_torch(keys), wp.from_torch(count),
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
        keys = self._keys(query, positions, kind, left, right, low, high, lower, upper, excluded_keys)
        if keys is None:
            # The broad prefilter's scratch limit is independent of the
            # actual admitted row capacity. Use the exact bounded tree path.
            from .self_contact_spatial import query_pairs
            self.fallbacks += 1
            return query_pairs(query, positions, kind, capacity, excluded_keys=excluded_keys)
        a, b = keys.div(len(right), rounding_mode='floor'), keys.remainder(len(right))
        gap = torch.maximum(low[b]-upper[a], lower[a]-high[b]).clamp_min(0.)
        source_magnitude = source.abs().amax((1, 2))
        target_magnitude = target.abs().amax((1, 2))
        scale = torch.maximum(source_magnitude[a], target_magnitude[b]).clamp_min(1.)
        slack = 128 * torch.finfo(positions.dtype).eps * scale
        radius = query.query_radius
        if self.guard_only_motion_radius and query.guard_filter_keys is not None:
            original_filter = query.filter_keys[0 if kind == 9 else 1]
            contact_retention = query.margin + query.gap
            guard_radius = max(2. * query.motion_budget, contact_retention)
            if len(original_filter) and guard_radius < radius:
                slot = torch.searchsorted(original_filter, keys).clamp_max(len(original_filter) - 1)
                guard_only = original_filter[slot] == keys
                # Excluded topology contributes no force. An AABB lower
                # bound beyond both primitives' full swept travel proves
                # this guard-only pair cannot intersect in the interval.
                radius = torch.where(guard_only, guard_radius, radius)
        mask = safe_norm(gap) <= radius + slack
        responsive = query.responsive_particles
        if responsive is not None:
            mask &= responsive[left[a]].any(-1) | responsive[right[b]].any(-1)
        pairs = torch.stack((a, b), -1)[mask]
        if query.rest_radius and len(pairs):
            compute = vertex_face if kind == 9 else edge_edge
            geometry = compute(query.rest[query._owners(kind, pairs)])
            pairs = pairs[geometry.distance >= query.rest_radius]
        if len(pairs) > capacity:
            raise SelfContactCapacityError()
        return pairs
