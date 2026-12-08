"""Reject nonadjacent shell edge crossings at a proposed endpoint."""

from collections import OrderedDict

import torch
import warp as wp


wp.set_module_options({'enable_backward': False, 'enable_fma': False})


@wp.func
def _deep_crossing(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, triangle: wp.mat33d, depth: wp.float64):
    edge1 = b - a
    edge2 = c - a
    normal = wp.cross(edge1, edge2)
    length = wp.max(wp.length(normal), wp.float64(1e-20))
    eps = wp.float64(1e-5)
    for i in range(3):
        point = triangle[i]
        side = triangle[(i + 1) % 3] - point
        h = wp.cross(side, edge2)
        determinant = wp.dot(edge1, h)
        if wp.abs(determinant) <= wp.float64(1e-12):
            continue
        d = point - a
        q = wp.cross(d, edge1)
        u = wp.dot(d, h) / determinant
        v = wp.dot(side, q) / determinant
        t = wp.dot(edge2, q) / determinant
        if u > eps and v > eps and u + v < wp.float64(1.0) - eps and t > eps and t < wp.float64(1.0) - eps:
            separation = wp.min(wp.abs(wp.dot(d, normal)), wp.abs(wp.dot(d + side, normal)))
            if separation > length * depth:
                return True
    return False


@wp.kernel
def _intersections(
    tree: wp.uint64, lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3l), depth: wp.float64,
    canonical_peer: bool, peer: wp.array(dtype=wp.int64),
):
    first = wp.tid()
    left = faces[first]
    a, b, c = x[left[0]], x[left[1]], x[left[2]]
    query = wp.bvh_query_aabb(tree, lo[first], hi[first])
    second = int(0)
    best = int(faces.shape[0])
    while wp.bvh_query_next(query, second):
        if second <= first or second >= best:
            continue
        right = faces[second]
        shared = bool(False)
        for i in range(3):
            for j in range(3):
                shared = shared or left[i] == right[j]
        if shared:
            continue
        d, e, f = x[right[0]], x[right[1]], x[right[2]]
        if (_deep_crossing(a, b, c, wp.matrix_from_rows(d, e, f), depth)
                or _deep_crossing(d, e, f, wp.matrix_from_rows(a, b, c), depth)):
            if not canonical_peer:
                peer[first] = wp.int64(second)
                return
            # Compute the same repair witness after refits and fresh builds.
            best = second
    if best < faces.shape[0]:
        peer[first] = wp.int64(best)


@wp.func
def _rounded_native(point: wp.vec3d):
    return wp.vec3d(wp.float64(wp.float32(point[0])), wp.float64(wp.float32(point[1])),
                    wp.float64(wp.float32(point[2])))


@wp.kernel
def _known_crossing(
    x: wp.array(dtype=wp.vec3d), faces: wp.array(dtype=wp.vec3l),
    first: wp.array(dtype=wp.int64), second: wp.array(dtype=wp.int64),
    depth: wp.float64, native_float32: bool, found: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    left, right = faces[first[row]], faces[second[row]]
    a, b, c = x[left[0]], x[left[1]], x[left[2]]
    d, e, f = x[right[0]], x[right[1]], x[right[2]]
    crossing = (_deep_crossing(a, b, c, wp.matrix_from_rows(d, e, f), depth)
                or _deep_crossing(d, e, f, wp.matrix_from_rows(a, b, c), depth))
    if native_float32 and not crossing:
        aa, bb, cc = _rounded_native(a), _rounded_native(b), _rounded_native(c)
        dd, ee, ff = _rounded_native(d), _rounded_native(e), _rounded_native(f)
        crossing = (_deep_crossing(aa, bb, cc, wp.matrix_from_rows(dd, ee, ff), depth)
                    or _deep_crossing(dd, ee, ff, wp.matrix_from_rows(aa, bb, cc), depth))
    if crossing:
        wp.atomic_max(found, 0, wp.int32(1))


class ShellCrossingGuard:
    def __init__(self, faces, maximum_depth, *, capture_cuda=False, screen_known_crossings=False,
                 screen_endpoint_crossings=False, canonical_peer=False, transport_extension_rings=0,
                 cache_checks=False, paired_native_query=False, local_separation=False,
                 separate_existing_overlap=False):
        self.faces = faces.contiguous()
        self.maximum_depth = maximum_depth
        self.bounds = None
        self.tree = None
        self._peer_cache = None
        self._native_check = None
        self._checked_poses = OrderedDict() if cache_checks else None
        self.checked_query_calls = 0
        self.checked_query_hits = 0
        self.capture_cuda = capture_cuda
        self.vertex_count = int(faces.max().item()) + 1 if capture_cuda and len(faces) else None
        self.screen_known_crossings = screen_known_crossings
        self.known_crossing_checks = 0
        self.known_crossing_rejections = 0
        self.screen_endpoint_crossings = screen_endpoint_crossings
        self.canonical_peer = canonical_peer
        self.transport_extension_rings = transport_extension_rings
        self.endpoint_crossing_checks = 0
        self.endpoint_crossing_rejections = 0
        self._recent_crossing = None
        self.paired_native_query = paired_native_query
        self.local_separation = local_separation
        self.separate_existing_overlap = separate_existing_overlap
        self.local_separation_attempts = 0
        self.local_separation_cleared = 0
        self.existing_overlap_separation_attempts = 0
        self.existing_overlap_separation_cleared = 0
        self._captured_queries = {}
        self.capture_error = None
        self.graph_replays = 0

    def _peers(self, points):
        # Some callers include a static world node after the cloth. Remove
        # it before identifying the pose as well as before replaying it.
        if self.vertex_count is not None:
            points = points[:self.vertex_count]
        key = None
        if not torch.is_grad_enabled() and not points.is_inference():
            # The same proposal is checked during repair, admission and
            # terminal diagnostics. All checks use immutable Torch poses.
            key = (points.data_ptr(), points._version, points.shape, points.stride())
            if self._peer_cache is not None and self._peer_cache[0] == key:
                return self._peer_cache[2]
        peers = self._query_with_replay(points)
        if key is not None:
            self._peer_cache = (key, points, peers)
        return peers

    def _query_with_replay(self, points, *, paired=False):
        if (not self.capture_cuda or not points.is_cuda or torch.is_grad_enabled()
                or torch.cuda.is_current_stream_capturing() or self.capture_error is not None):
            return self._query_result(points, paired=paired)
        if self.tree is None:
            # Build and warm the exact query before capturing in-place refits.
            return self._query_result(points, paired=paired)
        if paired not in self._captured_queries:
            self._capture_query(points, paired=paired)
            if paired not in self._captured_queries:
                return self._query_result(points, paired=paired)
        source, result, graph = self._captured_queries[paired]
        if points.shape != source.shape or points.dtype != source.dtype or points.device != source.device:
            return self._query_result(points, paired=paired)
        source.copy_(points)
        graph.replay()
        self.graph_replays += 1
        # Accepted and native-rounding caches need distinct immutable results.
        return result.clone()

    def _capture_query(self, points, *, paired):
        current = torch.cuda.current_stream(points.device)
        stream = torch.cuda.Stream(device=points.device)
        source = points.contiguous().clone()
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(current)
        try:
            with torch.cuda.graph(graph, stream=stream):
                result = self._query_result(source, paired=paired, sync_stream=False)
        except RuntimeError as error:
            self.capture_error = str(error)
        else:
            self._captured_queries[paired] = source, result, graph
        finally:
            current.wait_stream(stream)

    def _query_result(self, points, *, paired, sync_stream=True):
        peers = self._query(points, sync_stream=sync_stream)
        if not paired:
            return peers
        represented = self._query(points.float().to(points.dtype), sync_stream=sync_stream)
        # Preserve the raw witness list whenever any raw triangle crosses.
        # Keep this decision on device, within the captured graph.
        return torch.where((peers >= 0).any(), peers, represented)

    def _query(self, points, *, sync_stream=True):
        triangles = points[self.faces] - points[0]
        lower, upper = triangles.amin(1).float(), triangles.amax(1).float()
        lower = torch.nextafter(lower, torch.full_like(lower, -torch.inf))
        upper = torch.nextafter(upper, torch.full_like(upper, torch.inf))
        stream = wp.stream_from_torch(torch.cuda.current_stream(points.device)) if points.is_cuda else None
        peers = self.faces.new_full((len(self.faces),), -1)
        with wp.ScopedStream(stream, sync_enter=sync_stream):
            if self.tree is None:
                self.bounds = lower, upper
                self.warp_bounds = tuple(wp.from_torch(value, dtype=wp.vec3) for value in self.bounds)
                self.tree = wp.Bvh(*self.warp_bounds, constructor='median')
            else:
                self.bounds[0].copy_(lower)
                self.bounds[1].copy_(upper)
                self.tree.refit()
            wp.launch(_intersections, dim=len(self.faces), device=str(points.device), stream=stream,
                      inputs=(self.tree.id, *self.warp_bounds, wp.from_torch(points.contiguous(), dtype=wp.vec3d),
                              wp.from_torch(self.faces, dtype=wp.vec3l), self.maximum_depth,
                              self.canonical_peer, wp.from_torch(peers)))
        return peers

    def _checked_peers(self, points, native_float32):
        cache = self._checked_poses
        if cache is None or torch.is_grad_enabled() or points.is_inference():
            return self._check_raw_and_native(points, native_float32)
        self.checked_query_calls += 1
        key = (points.data_ptr(), points._version, points.shape, points.stride(), native_float32)
        if key in cache:
            self.checked_query_hits += 1
            cache.move_to_end(key)
            return cache[key][1]
        peers = self._check_raw_and_native(points, native_float32)
        # Retain storage along with the witness so the same address cannot
        # be reused by an unrelated trial. In-place writes change the key.
        cache[key] = points, peers
        if len(cache) > 12:
            cache.popitem(last=False)
        return peers

    def _check_raw_and_native(self, points, native_float32):
        if native_float32 and self.paired_native_query and points.is_cuda:
            if self.vertex_count is not None:
                points = points[:self.vertex_count]
            return self._query_with_replay(points, paired=True)
        peers = self._peers(points)
        if not native_float32 or bool((peers >= 0).any()):
            return peers
        if self._native_check is not None and self._native_check[0] is peers:
            return self._native_check[1]
        # The next query reads the native buffer. Certify its represented
        # geometry as well as the internal proposal before publishing it.
        cache = self._peer_cache
        represented = self._peers(points.float().to(points.dtype))
        self._peer_cache = cache
        self._native_check = (peers, represented)
        return represented

    def valid(self, points, *, native_float32=False):
        if self._recent_crossing is not None:
            first, second = self._recent_crossing
            self.endpoint_crossing_checks += 1
            if self._still_crosses(points, first, second, native_float32):
                self.endpoint_crossing_rejections += 1
                return first.new_zeros((1,), dtype=torch.bool)
            self._recent_crossing = None
        peers = self._checked_peers(points, native_float32)
        crossed = peers >= 0
        if self.screen_endpoint_crossings and bool(crossed.any()):
            # These pairs came from a complete query. Revalidate geometry on
            # every new pose. A miss still needs the complete query.
            first = torch.where(crossed)[0][:24]
            self._recent_crossing = first, peers[first]
            return first.new_zeros((1,), dtype=torch.bool)
        return (~crossed.any())[None]

    def _still_crosses(self, points, first, second, native_float32):
        found = first.new_zeros(1, dtype=torch.int32)
        stream = wp.stream_from_torch(torch.cuda.current_stream(points.device)) if points.is_cuda else None
        wp.launch(_known_crossing, len(first), device=str(points.device), stream=stream, inputs=(
            wp.from_torch(points.contiguous(), dtype=wp.vec3d), wp.from_torch(self.faces, dtype=wp.vec3l),
            wp.from_torch(first), wp.from_torch(second), self.maximum_depth, native_float32, wp.from_torch(found)))
        return bool(found[0])

    @staticmethod
    def _native_float32(scene):
        snapshot = getattr(getattr(scene, 'candidates', None), 'self_snapshot', None)
        return getattr(snapshot, 'native_float32_positions', False)

    def _transport_ring(self, scene, reference, points, affected):
        incident = self.faces[affected[self.faces].any(-1)].flatten()
        strength = points.new_zeros(len(points))
        strength[incident] = .5
        strength[affected] = 1.
        strength = strength * scene.movable[:len(points)]
        return incident, (points - reference.x[0]) * strength[:, None]

    def path_transport_candidates(self, scene, reference, trial, blocked):
        """Shorten the motion of primitives that lack a path certificate."""
        from .data import State

        points = trial.x[0]
        affected = torch.zeros(len(points), device=points.device, dtype=torch.bool)
        for owners in blocked:
            affected[owners.flatten()] = True
        _, travel = self._transport_ring(scene, reference, points, affected)
        for reduction in (.5, .75, .875, 1., .25):
            yield State((points - reduction * travel)[None], trial.q, trial.v, trial.omega, trial.history)

    def crossing_transport_candidates(self, scene, reference, trial, *, extra_rings=0, exhausted=False):
        """Propose shorter mobile transports for every affected face neighborhood."""
        from .data import State

        points = trial.x[0]
        native_float32 = self._native_float32(scene)
        peers = self._checked_peers(points, native_float32)
        first = torch.where(peers >= 0)[0]
        if not 0 < len(first) <= 24:
            if 24 < len(first) <= 96 and exhausted and self.local_separation:
                separated = self._local_separation(scene, reference, trial, native_float32)
                if separated is not None:
                    yield separated
            return
        affected = torch.zeros(len(points), device=points.device, dtype=torch.bool)
        second = peers[first]
        affected[self.faces[torch.cat((first, second))].flatten()] = True
        # Blend one triangle ring at half strength to avoid a sharp
        # displacement discontinuity. Prescribed positions stay fixed.
        extension = self.transport_extension_rings if exhausted else 0
        for ring in range(1 + max(extra_rings, extension)):
            incident, travel = self._transport_ring(scene, reference, points, affected)
            for reduction in (.5, .75, .875, 1., .25):
                shortened = points - reduction * travel
                if self.screen_known_crossings:
                    self.known_crossing_checks += 1
                    if self._still_crosses(shortened, first, second, native_float32):
                        self.known_crossing_rejections += 1
                        continue
                if bool(self.valid(shortened, native_float32=native_float32).all()):
                    yield State(shortened[None], trial.q, trial.v, trial.omega, trial.history)
            if ring and extension:
                # Moving a transition ring can itself cross another fold.
                # Try preserving that ring's original transport, then allow
                # the caller to recheck strain, path, and all contact bounds.
                local = (affected & scene.movable[:len(points)])[:, None]
                shortened = torch.where(local, reference.x[0], points)
                if bool(self.valid(shortened, native_float32=native_float32).all()):
                    yield State(shortened[None], trial.q, trial.v, trial.omega, trial.history)
            affected[incident] = True
        if exhausted and self.local_separation:
            separated = self._local_separation(scene, reference, trial, native_float32)
            if separated is not None:
                yield separated

    def _local_separation(self, scene, reference, trial, native_float32):
        from .data import State
        from .shell_crossing_separation import bounded_separation

        self.local_separation_attempts += 1
        inverse_mass = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)
        corrected = bounded_separation(self, reference.x[0], trial.x[0], inverse_mass,
                                       .25 * scene.geometry_oracle.motion_budget, passes=6,
                                       native_float32=native_float32)
        clear = bool(self.valid(corrected, native_float32=native_float32).all())
        if not clear and self.separate_existing_overlap:
            self.existing_overlap_separation_attempts += 1
            corrected = bounded_separation(self, reference.x[0], trial.x[0], inverse_mass,
                                           .25 * scene.geometry_oracle.motion_budget, passes=6,
                                           native_float32=native_float32, allow_shallow_overlap=True)
            clear = bool(self.valid(corrected, native_float32=native_float32).all())
            self.existing_overlap_separation_cleared += int(clear)
        if not clear:
            return None
        self.local_separation_cleared += 1
        return State(corrected[None], trial.q, trial.v, trial.omega, trial.history)

    def repair(self, scene, reference, trial):
        """Use the incoming contact side to separate a small cluster of crossing faces."""
        from .data import State
        from .inertial_motion_readout import limit_vector
        from .self_contact_geometry import vertex_face

        points = trial.x[0]
        peers = self._checked_peers(points, self._native_float32(scene))
        first = torch.where(peers >= 0)[0]
        if not 0 < len(first) <= 24:
            return trial
        second = peers[first]
        forward = torch.stack((first, second), -1)
        face_pairs = torch.stack((forward, forward.flip(-1)), 1)
        owners = self.faces[face_pairs]
        previous = reference.x[0, owners]
        current = points[owners]
        vertices, faces = current.unbind(2)
        a, b, c = faces.unbind(2)
        old_face = previous[:, :, 1]
        old_edge = old_face[:, :, 1:] - old_face[:, :, :1]
        old_normal = torch.linalg.cross(old_edge[:, :, 0], old_edge[:, :, 1])
        previous_gap = ((previous[:, :, 0] - old_face[:, :, :1]) * old_normal[:, :, None]).sum(-1)
        consistent_side = (previous_gap >= 0.).all(-1) | (previous_gap <= 0.).all(-1)
        side = torch.where(previous_gap.sum(-1) >= 0., 1., -1.)
        normal = torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a), dim=-1) * side[..., None]
        gap = ((vertices - a[:, :, None]) * normal[:, :, None]).sum(-1)
        error, corner = (-gap).max(-1)
        error = error.masked_fill(~consistent_side, torch.inf)
        value, direction = error.min(-1)
        eligible = torch.isfinite(value) & (value > 0.) & (value <= scene.geometry_oracle.motion_budget)
        if not bool(eligible.any()):
            return trial
        item = torch.where(eligible)[0]
        facing = direction[item]
        vertex = owners[item, facing, 0, corner[item, facing]]
        triangle = owners[item, facing, 1]
        axis = normal[item, facing]
        # Apply equal and opposite position impulses to the vertex and
        # to the opposing triangle. Pins have zero mobility.
        inverse = torch.where(scene.movable, scene.mass.clamp_min(1e-20).reciprocal(), 0.)
        ids = torch.cat((triangle, vertex[:, None]), -1)
        local = vertex_face(points[ids]).weights
        weights = local[:, 1] - local[:, 0]
        mobility = inverse[ids]
        denominator = (mobility * weights.square()).sum(-1)
        impulse = (value[item] + 1e-7) / denominator.clamp_min(1e-20)
        move = (impulse[:, None] * mobility * weights)[..., None] * axis[:, None]
        displacement = torch.zeros_like(points).index_add(0, ids.flatten(), move.flatten(0, 1))
        contacts = points.new_zeros(len(points)).index_add(0, ids.flatten(), (mobility > 0.).flatten().to(points))
        budget = scene.geometry_oracle.motion_budget
        corrected = points + limit_vector(displacement / contacts.clamp_min(1.)[:, None], .25 * budget)
        bounded = reference.x[0] + limit_vector(corrected - reference.x[0], .99 * budget)
        corrected = torch.where((scene.movable & (contacts > 0.))[:, None], bounded, points)
        return State(corrected[None], trial.q, trial.v, trial.omega, trial.history)
