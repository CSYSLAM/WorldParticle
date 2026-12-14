import os
import torch
from .rigid_collision import RigidContacts
from .rigid_support_readout import apply as support_apply

_BUCKET = 64
_MAX_ENTRIES = 64
IN_SUPER_GRAPH = False


def _pad_cap(n):
    return max(_BUCKET, ((n + _BUCKET - 1) // _BUCKET) * _BUCKET)


def _alloc_padded_contacts(cands, cap, world_id):
    def _z(t, fill=0):
        out = torch.empty((cap, *t.shape[1:]), device=t.device, dtype=t.dtype)
        out.fill_(fill); return out
    normal = _z(cands.normal, 0.0); normal[:, 2] = 1.0
    return RigidContacts(
        _z(cands.owners, world_id), _z(cands.shapes, -1), _z(cands.points, 0.0),
        _z(cands.offsets, 0.0), normal, _z(cands.margins, -1e3),
        _z(cands.surface_velocity, 0.0), _z(cands.material, 0.0),
        _z(cands.damping, 0.0), _z(cands.mu, 0.0), _z(cands.physical_margin, 0.0),
        _z(cands.source_slots, cap - 1), _z(cands.point_ids, -1), 0, cap, cands.capacity)

def _copy_contacts(dst, src, n, world_id):
    prev_n = getattr(dst, '_last_n', len(dst.owners))
    need_fill = n < prev_n
    for name, fill in (("owners", world_id), ("shapes", -1), ("points", 0.0),
        ("offsets", 0.0), ("margins", -1e3), ("surface_velocity", 0.0),
        ("material", 0.0), ("damping", 0.0), ("mu", 0.0), ("physical_margin", 0.0),
        ("source_slots", len(dst.owners) - 1), ("point_ids", -1)):
        d, s = getattr(dst, name), getattr(src, name)
        d[:n].copy_(s)
        if need_fill:
            d[n:prev_n].fill_(fill)
    dst.normal[:n].copy_(src.normal)
    if need_fill:
        dst.normal[n:prev_n, :2].zero_(); dst.normal[n:prev_n, 2].fill_(1.0)
    dst._last_n = n
    dst.generation = src.generation; dst.source_count = len(dst.owners)

class _BucketEntry:
    def __init__(self):
        self.graph = None; self.stream = None; self.keepalive = None
        self.s_cands = None; self.s_incidence = None
        self.s_x = self.s_q = self.s_v = self.s_w = self.s_f = self.s_t = None
        self.s_hist = None
        self.out_x = self.out_q = self.out_v = self.out_w = None
        self.out_hist = self.out_ok = self.out_sup_count = self.out_diag = None


class RigidSuperGraphRunner:
    def __init__(self):
        self.buckets = {}; self.entries = {}; self._last_labels = None
        self.captures = 0; self.hits = 0; self.fallbacks = 0

    def can_run(self, solver, start, cands):
        if os.environ.get('WP_VBD_NO_SUPER_GRAPH', '0') == '1': return False
        if not torch.cuda.is_available() or start.x.device.type != 'cuda': return False
        if not getattr(solver.scene, 'compiled_response_kernels', False): return False
        if len(cands.owners) == 0: return False
        return True

    def run(self, solver, start, cands, force, torque, dt):
        global IN_SUPER_GRAPH
        scene = solver.scene; State = type(start); n = len(cands.owners); cap = _pad_cap(n)
        world_id = int(scene.movable.shape[0] - 1)
        hist_in = getattr(start, 'history', None)
        hist_keys = () if hist_in is None else tuple(sorted(hist_in.keys()))
        entry = self.buckets.get(cap)
        if entry is None:
            entry = _BucketEntry()
            entry.s_cands = _alloc_padded_contacts(cands, cap, world_id)
            entry.s_incidence = torch.full((cap, 4), -1, device=cands.owners.device, dtype=torch.long)
            self.buckets[cap] = entry
        _copy_contacts(entry.s_cands, cands, n, world_id)
        entry.s_incidence[:, :2].copy_(entry.s_cands.owners)
        depth = entry.s_cands.geometry(scene, start)[-1][0]
        potential = (depth + 2.0 * solver.oracle.motion_budget >= 0)
        scene.update_graph(entry.s_cands.owners, potential)
        scene.layout.incidence = entry.s_incidence
        labels = tuple(getattr(scene, '_component_labels', ()))
        if self._last_labels is not None and labels != self._last_labels:
            torch.cuda.current_stream().synchronize(); self.entries.clear()
        self._last_labels = labels
        g_key = (cap, hist_keys, float(dt), labels)
        g_entry = self.entries.get(g_key)
        if g_entry is None:
            if len(self.entries) >= _MAX_ENTRIES:
                torch.cuda.current_stream().synchronize(); self.entries.clear()
            g_entry = _BucketEntry(); g_entry.s_cands = entry.s_cands
            g_entry.s_x = start.x.detach().clone(); g_entry.s_q = start.q.detach().clone()
            g_entry.s_v = start.v.detach().clone(); g_entry.s_w = start.omega.detach().clone()
            g_entry.s_f = force.detach().clone(); g_entry.s_t = torque.detach().clone()
            g_entry.s_hist = None if hist_in is None else {k: hist_in[k].detach().clone() for k in hist_keys}
            s_start = State(g_entry.s_x, g_entry.s_q, g_entry.s_v, g_entry.s_w, history=g_entry.s_hist)
            scene.candidates = g_entry.s_cands; scene.geometry_oracle = solver.oracle
            def _body():
                res, diag = solver.network(scene, s_start, dt, learned=solver.learned, force=g_entry.s_f, torque=g_entry.s_t)
                sup = diag.get('rigid_support_contact'); sup_cnt = None
                if sup is not None and (solver.support_readout is not None or scene.metadata.get('packed_rigid_static_support', False)):
                    res, sup_cnt = support_apply(scene, s_start, res, g_entry.s_cands, sup, dt, solver.support_readout)
                return res, diag, (diag['accepted'].all() & diag['finite'] & (~diag['rejected_entities']).all()), sup_cnt
            cur = torch.cuda.current_stream(); stream = torch.cuda.Stream(); stream.wait_stream(cur)
            IN_SUPER_GRAPH = True
            try:
                with torch.no_grad(), torch.cuda.stream(stream):
                    _body()
                    cur.wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream): res, diag, ok, sup_cnt = _body()
                    graph.replay()
            finally:
                IN_SUPER_GRAPH = False
            cur.wait_stream(stream)
            g_entry.graph = graph; g_entry.stream = stream
            g_entry.keepalive = (scene.layout, dict(getattr(scene, '_hierarchy_plans', {})), getattr(scene, '_protected_topology', None), dict(getattr(scene, '_transport_plans', {})), getattr(scene, '_vector_active_components', None), dict(getattr(scene, '_hierarchy_material_masks', {})), getattr(scene, 'interaction_id', None), getattr(scene, 'interaction_entities', None))
            g_entry.out_x, g_entry.out_q, g_entry.out_v, g_entry.out_w = res.x, res.q, res.v, res.omega
            g_entry.out_hist, g_entry.out_ok, g_entry.out_sup_count, g_entry.out_diag = res.history, ok, sup_cnt, diag
            self.entries[g_key] = g_entry; self.captures += 1
        else:
            g_entry.s_x.copy_(start.x); g_entry.s_q.copy_(start.q)
            g_entry.s_v.copy_(start.v); g_entry.s_w.copy_(start.omega)
            g_entry.s_f.copy_(force); g_entry.s_t.copy_(torque)
            if hist_in is not None:
                for k in hist_keys: g_entry.s_hist[k].copy_(hist_in[k])
            scene.candidates = g_entry.s_cands; scene.geometry_oracle = solver.oracle
            g_entry.graph.replay()
            self.hits += 1
        if not bool(g_entry.out_ok):
            self.fallbacks += 1
            return None
        out_hist = None
        if g_entry.out_hist is not None:
            out_hist = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in g_entry.out_hist.items()}
        return State(g_entry.out_x, g_entry.out_q, g_entry.out_v, g_entry.out_w, history=out_hist), g_entry.out_diag, g_entry.out_sup_count
