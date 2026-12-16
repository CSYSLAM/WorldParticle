import os
from types import SimpleNamespace
import torch

_INC_OBJ_CACHE = {}
_JCOORD_CACHE = {}
STATS = {'inc_hits': 0, 'inc_caps': 0, 'jc_hits': 0, 'jc_caps': 0, 'merit_hits': 0, 'merit_caps': 0, 'merit_fails': 0, 'ortho_hits': 0, 'ortho_caps': 0, 'tet_hits': 0, 'tet_caps': 0, 'enc_hits': 0, 'enc_caps': 0}
_CAP_STREAM = None
def _cap_stream():
    global _CAP_STREAM
    if _CAP_STREAM is None: _CAP_STREAM = torch.cuda.Stream()
    return _CAP_STREAM

def enabled():
    return os.environ.get('WP_VBD_SOFT_GRAPH', '1') != '0'

def fp16_neural_enabled():
    return os.environ.get('WP_VBD_FP16_NEURAL', '1') != '0'

def _can_capture(tensor):
    return (
        enabled()
        and tensor.is_cuda
        and not torch.is_grad_enabled()
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    )

def _ptr(t):
    return (t.data_ptr(), t.shape, t._version) if (t is not None and len(t)) else (0, (), 0)

def incremental_objective_graph(scene, state, start, tx, tq, dt, contacts, raw_fn):
    if not _can_capture(state.x) or contacts.numel() != 0:
        return None
    from .mixed_state import State
    key = (
        tuple(state.x.shape), tuple(state.q.shape), state.x.dtype, float(dt), getattr(scene, 'n', state.x.shape[1]),
        _ptr(getattr(scene, 'tets', None)), _ptr(getattr(scene, 'tris', None)),
        _ptr(getattr(scene, 'bend_edges', None)), _ptr(scene.mass),
        getattr(scene, 'residual_tet_volume_barrier', 0.),
        getattr(scene, 'residual_tet_expansion_activation', 0.),
        getattr(scene, 'residual_tet_distortion_activation', 0.),
    )
    entry = _INC_OBJ_CACHE.get(key)
    if entry is None:
        STATS['inc_caps'] += 1
        sx, sq = state.x.clone(), state.q.clone()
        stx, stq = start.x.clone(), start.q.clone()
        ttx, ttq = tx.clone(), tq.clone()
        sc = contacts.clone()
        s_state = State(sx, sq, state.v, state.omega, state.history)
        s_start = State(stx, stq, start.v, start.omega, start.history)
        raw_fn(scene, s_state, s_start, ttx, ttq, dt, sc)
        torch.cuda.synchronize()
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = raw_fn(scene, s_state, s_start, ttx, ttq, dt, sc)
        entry = (g, sx, sq, stx, stq, ttx, ttq, out)
        _INC_OBJ_CACHE[key] = entry
    else:
        STATS['inc_hits'] += 1
    g, sx, sq, stx, stq, ttx, ttq, out = entry
    sx.copy_(state.x); sq.copy_(state.q)
    stx.copy_(start.x); stq.copy_(start.q)
    ttx.copy_(tx); ttq.copy_(tq)
    g.replay()
    return out.clone()

def joint_coordinates_graph(scene, state, previous, jacobian, known_single_axis, coord_fn):
    if os.environ.get("WP_VBD_JC_GRAPH", "0") != "1" or not _can_capture(state.x) or not known_single_axis or previous is None:
        return None
    j = scene.joint_spec
    ids = j.owners
    key = (
        tuple(state.x.shape), tuple(state.q.shape), tuple(previous.shape),
        state.x.dtype, bool(jacobian),
        _ptr(j.frames), _ptr(j.owners), _ptr(scene.body_com), _ptr(j.coordinate_offset),
    )
    entry = _JCOORD_CACHE.get(key)
    if entry is None:
        STATS['jc_caps'] += 1
        sx, sq, sp = state.x.clone(), state.q.clone(), previous.clone()
        com = scene.body_com[ids]
        coord_fn(j, sx[:, ids], sq[:, ids], com, previous_angle=sp, jacobian=jacobian, known_single_axis=True, return_tensors=True)
        torch.cuda.synchronize()
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = coord_fn(j, sx[:, ids], sq[:, ids], com, previous_angle=sp, jacobian=jacobian, known_single_axis=True, return_tensors=True)
        entry = (g, sx, sq, sp, out)
        _JCOORD_CACHE[key] = entry
    else:
        STATS['jc_hits'] += 1
    g, sx, sq, sp, out = entry
    sx.copy_(state.x); sq.copy_(state.q); sp.copy_(previous)
    g.replay()
    return tuple(None if t is None else t.clone() for t in out)

def make_merit_graph_fn(raw_fn):
    if os.environ.get("WP_VBD_MERIT_GRAPH", "1") != "1" or not enabled() or torch.is_grad_enabled():
        return raw_fn
    from .mixed_state import State
    box = {'state': 0, 'entry': None, 'failed': False}
    def wrapped(candidate):
        if box['failed'] or not _can_capture(candidate.x):
            return raw_fn(candidate)
        st = box['state']
        if st == 0:
            box['state'] = 1
            box['shape'] = (candidate.x.shape, candidate.q.shape, candidate.x.dtype)
            _s = _cap_stream()
            _s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(_s):
                _r = raw_fn(candidate)
            torch.cuda.current_stream().wait_stream(_s)
            return _r
        if st == 1:
            if (candidate.x.shape, candidate.q.shape, candidate.x.dtype) != box['shape']:
                box['failed'] = True
                return raw_fn(candidate)
            sx, sq, sv, sw = candidate.x.clone(), candidate.q.clone(), candidate.v.clone(), candidate.omega.clone()
            s_cand = State(sx, sq, sv, sw, candidate.history)
            try:
                _s = _cap_stream()
                _s.wait_stream(torch.cuda.current_stream())
                torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=_s):
                    out = raw_fn(s_cand)
                torch.cuda.current_stream().wait_stream(_s)
                box['entry'] = (g, sx, sq, sv, sw, out)
                box['state'] = 2
                STATS['merit_caps'] += 1
                g.replay()
                return out.clone()
            except Exception as _e:
                pass
                box['failed'] = True
                STATS['merit_fails'] += 1
                return raw_fn(candidate)
        g, sx, sq, sv, sw, out = box['entry']
        if (candidate.x.shape, candidate.q.shape, candidate.x.dtype) != box['shape']:
            return raw_fn(candidate)
        STATS['merit_hits'] += 1
        sx.copy_(candidate.x); sq.copy_(candidate.q); sv.copy_(candidate.v); sw.copy_(candidate.omega)
        g.replay()
        return out.clone()
    return wrapped

def metric_apply_graph(metric, value, apply_fn):
    if not _can_capture(value):
        return None
    cache = getattr(metric, '_apply_graphs', None)
    if cache is None:
        cache = {}
        metric._apply_graphs = cache
    key = (tuple(value.shape), value.dtype)
    entry = cache.get(key)
    if entry is None:
        sv = value.clone()
        apply_fn(metric.local, metric.terms, metric.dof, sv)
        torch.cuda.synchronize()
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = apply_fn(metric.local, metric.terms, metric.dof, sv)
        entry = (g, sv, out)
        cache[key] = entry
        STATS['metric_caps'] = STATS.get('metric_caps', 0) + 1
    else:
        STATS['metric_hits'] = STATS.get('metric_hits', 0) + 1
    g, sv, out = entry
    sv.copy_(value)
    g.replay()
    return out.clone()

_ORTHO_CACHE = {}
def orthogonalize_graph(z, energy, rank_relative, raw_fn):
    if not _can_capture(z):
        return raw_fn(z, energy, rank_relative)
    key = (z.shape, energy.shape, z.dtype, energy.dtype, float(rank_relative))
    entry = _ORTHO_CACHE.get(key)
    if entry is None:
        if len(_ORTHO_CACHE) >= 32: _ORTHO_CACHE.clear()
        sz, se = z.clone(), energy.clone()
        _s = _cap_stream()
        _s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_s): raw_fn(sz, se, rank_relative)
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=_s):
            out0, out1 = raw_fn(sz, se, rank_relative)
        torch.cuda.current_stream().wait_stream(_s)
        entry = (g, sz, se, out0, out1)
        _ORTHO_CACHE[key] = entry
        STATS['ortho_caps'] += 1
    else:
        g, sz, se, out0, out1 = entry
        sz.copy_(z); se.copy_(energy)
        STATS['ortho_hits'] += 1
    g.replay()
    return out0.clone(), out1.clone()

_TET_CACHE = {}
def tet_poly_min_graph(coefficients, alpha, raw_fn):
    c0, c1, c2, c3 = coefficients
    if not _can_capture(c0):
        return raw_fn(coefficients, alpha)
    key = (c0.shape, alpha.shape, c0.dtype, alpha.dtype)
    entry = _TET_CACHE.get(key)
    if entry is None:
        if len(_TET_CACHE) >= 32: _TET_CACHE.clear()
        sc = tuple(c.clone() for c in coefficients)
        sa = alpha.clone()
        _s = _cap_stream()
        _s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(_s): raw_fn(sc, sa)
        torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=_s):
            out = raw_fn(sc, sa)
        torch.cuda.current_stream().wait_stream(_s)
        entry = (g, sc, sa, out)
        _TET_CACHE[key] = entry
        STATS['tet_caps'] += 1
    else:
        g, sc, sa, out = entry
        for dst, src in zip(sc, coefficients): dst.copy_(src)
        sa.copy_(alpha)
        STATS['tet_hits'] += 1
    g.replay()
    return out.clone()

