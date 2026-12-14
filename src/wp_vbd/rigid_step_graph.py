"""Bucketed CUDA graph replay cache for pure-tensor rigid inference stages."""
from collections import OrderedDict
import torch

_CACHE_MAX = 8
_CACHE = OrderedDict()
_STATS = {}


def _enabled(scene, *tensors):
    if (torch.is_grad_enabled() or getattr(scene, 'rigid_force_replay', None) is None
            or torch.cuda.is_current_stream_capturing()):
        return False
    return all(t is not None and isinstance(t, torch.Tensor) and t.is_cuda for t in tensors)


def _pad_buf(t, dim, cap):
    shape = list(t.shape)
    shape[dim] = cap
    buf = torch.zeros(shape, device=t.device, dtype=t.dtype)
    buf.narrow(dim, 0, t.shape[dim]).copy_(t)
    return buf


def _copy_padded(dst, src, dim, count):
    if count < dst.shape[dim]:
        dst.narrow(dim, count, dst.shape[dim] - count).zero_()
    dst.narrow(dim, 0, count).copy_(src)


def _slice_out(x, dim, count):
    if isinstance(x, tuple):
        return tuple(_slice_out(v, dim, count) for v in x)
    if dim is None:
        return x.clone()
    return x.narrow(dim, 0, count).clone()


def replay_padded(tag, key_extra, count, fixed_inputs, contact_inputs, contact_dims, out_dims, fn):
    """Capture/replay `fn(*fixed, *contacts)` with bucket-64 contact padding."""
    cap = 64 * ((count + 63) // 64)
    device = fixed_inputs[0].device
    current = torch.cuda.current_stream(device)
    key = (
        tag, device, current.cuda_stream, cap, key_extra,
        tuple((t.shape, t.dtype) for t in fixed_inputs),
        tuple((t.shape[:d] + t.shape[d+1:], t.dtype) for t, d in zip(contact_inputs, contact_dims)),
    )
    st = _STATS.setdefault(tag, {'hits': 0, 'captures': 0})
    entry = _CACHE.get(key)
    if entry is None:
        if len(_CACHE) >= _CACHE_MAX:
            current.synchronize()
            _CACHE.popitem(last=False)
        stream = torch.cuda.Stream(device=device)
        s_fixed = [t.detach().clone(memory_format=torch.contiguous_format) for t in fixed_inputs]
        s_cont = [_pad_buf(t.detach(), d, cap) for t, d in zip(contact_inputs, contact_dims)]
        stream.wait_stream(current)
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                fn(*s_fixed, *s_cont)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.no_grad():
            s_out = fn(*s_fixed, *s_cont)
        current.wait_stream(stream)
        entry = (s_fixed, s_cont, s_out, graph)
        _CACHE[key] = entry
        st['captures'] += 1
        graph.replay()
        return tuple(_slice_out(o, d, count) for o, d in zip(s_out, out_dims))
    _CACHE.move_to_end(key)
    st['hits'] += 1
    s_fixed, s_cont, s_out, graph = entry
    for dst, src in zip(s_fixed, fixed_inputs):
        dst.copy_(src)
    for dst, src, d in zip(s_cont, contact_inputs, contact_dims):
        _copy_padded(dst, src, d, count)
    graph.replay()
    return tuple(_slice_out(o, d, count) for o, d in zip(s_out, out_dims))
