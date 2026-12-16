import os
from types import SimpleNamespace
import torch

_RETRACT_CACHE = {}
_ROWS_CACHE = {}
STATS = {'retract_hits': 0, 'retract_caps': 0, 'rows_hits': 0, 'rows_caps': 0}

def enabled():
    return os.environ.get('WP_VBD_MIMIC_GRAPH', '1') != '0'

mimic_graph_enabled = enabled

def _can_capture(tensor):
    return (
        enabled()
        and tensor.is_cuda
        and not torch.is_grad_enabled()
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    )

def _ptrs(*tensors):
    return tuple((t.data_ptr(), t.shape, t._version) for t in tensors)

def retract_cuda_graph(scene, x, q, passes):
    if not _can_capture(x):
        return None
    s = getattr(scene, 'mimic_spec', None)
    j = getattr(scene, 'joint_spec', None)
    if s is None or j is None:
        return None
    from .mimic_constraint import _retract_tensor, group_topology
    key = (passes, tuple(x.shape), tuple(q.shape), x.dtype, scene.length, _ptrs(s.pairs, s.coefficients, s.linear, j.frames, j.linear_axes, scene.body_com))
    entry = _RETRACT_CACHE.get(key)
    if entry is None:
        STATS['retract_caps'] += 1
        top = group_topology(scene, None, x.device)
        sx, sq = x.clone(), q.clone()
        _retract_tensor(scene, sx, sq, top, passes)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ox, oq, ov = _retract_tensor(scene, sx, sq, top, passes)
        entry = (g, sx, sq, ox, oq, ov)
        _RETRACT_CACHE[key] = entry
    else:
        STATS['retract_hits'] += 1
    g, sx, sq, ox, oq, ov = entry
    sx.copy_(x)
    sq.copy_(q)
    g.replay()
    return ox.clone(), oq.clone(), ov.clone()

def rows_cuda_graph(scene, x, q):
    if not _can_capture(x):
        return None
    s = getattr(scene, 'mimic_spec', None)
    j = getattr(scene, 'joint_spec', None)
    if s is None or j is None:
        return None
    from .mimic_constraint import _rows_tensor, _only_prismatic, _prismatic_pair_rows, relation
    prismatic = scene.metadata.get('prismatic_mimic_rows', False) and _only_prismatic(scene, s.linear)
    key = (prismatic, tuple(x.shape), tuple(q.shape), x.dtype, scene.length, _ptrs(s.pairs, s.coefficients, s.linear, j.frames, j.linear_axes, j.angular_axes, scene.body_com))
    entry = _ROWS_CACHE.get(key)
    if entry is None:
        STATS['rows_caps'] += 1
        owners, en = relation(scene)
        if prismatic:
            ids, com, frames, angular, linear, pairs = _prismatic_pair_rows(scene, j, s.pairs)
        else:
            ids, com, frames, angular, linear, pairs = j.owners, scene.body_com[j.owners], j.frames, j.angular_axes, j.linear_axes, s.pairs
        sx, sq = x.clone(), q.clone()
        _rows_tensor(sx[:, ids], sq[:, ids], com, frames, angular, linear, pairs, s.linear, s.coefficients, scene.length, owners, en, prismatic_only=prismatic)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = _rows_tensor(sx[:, ids], sq[:, ids], com, frames, angular, linear, pairs, s.linear, s.coefficients, scene.length, owners, en, prismatic_only=prismatic)
        entry = (g, sx, sq, out)
        _ROWS_CACHE[key] = entry
    else:
        STATS['rows_hits'] += 1
    g, sx, sq, out = entry
    sx.copy_(x)
    sq.copy_(q)
    g.replay()
    return SimpleNamespace(**dict(zip(('value','jacobian','owners','enabled','valid','coordinates'), (t.clone() for t in out))))
