import os, torch
from types import SimpleNamespace

STATS = {'jc_caps': 0, 'jc_hits': 0, 'je_caps': 0, 'je_hits': 0}
_JC_CACHE = {}
_JE_CACHE = {}
_SA_CACHE = {}
_STREAM = None

def _ok(t):
    return (os.environ.get("WP_VBD_JOINT_GRAPH", "1") == "1"
            and t.is_cuda and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing())

def _stream():
    global _STREAM
    if _STREAM is None: _STREAM = torch.cuda.Stream()
    return _STREAM

def _spec_key(spec):
    return (spec.owners.data_ptr(), spec.owners.shape, spec.enabled.shape,
            spec.angular_mode.data_ptr(), spec.angular_mode._version)

def coordinates_graph(spec, x, q, com, previous_angle, jacobian, known_single_axis, return_tensors, raw_fn):
    if _ok(x) and not known_single_axis:
        sk = (spec.angular_mode.data_ptr(), spec.angular_mode._version)
        sa = _SA_CACHE.get(sk)
        if sa is None:
            sa = not bool((spec.angular_mode >= 2).any())
            _SA_CACHE[sk] = sa
        known_single_axis = sa
    if not _ok(x) or not known_single_axis:
        return raw_fn(spec, x, q, com, previous_angle=previous_angle, jacobian=jacobian,
                      known_single_axis=known_single_axis, return_tensors=return_tensors)
    has_p = previous_angle is not None
    key = (_spec_key(spec), x.shape, q.shape, com.shape, x.dtype, has_p,
           previous_angle.shape if has_p else None, bool(jacobian))
    e = _JC_CACHE.get(key)
    if e is None:
        if len(_JC_CACHE) >= 32: _JC_CACHE.clear()
        sx, sq, sc = x.clone(), q.clone(), com.clone()
        sp = previous_angle.clone() if has_p else None
        s = _stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            raw_fn(spec, sx, sq, sc, previous_angle=sp, jacobian=jacobian, known_single_axis=True, return_tensors=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = raw_fn(spec, sx, sq, sc, previous_angle=sp, jacobian=jacobian, known_single_axis=True, return_tensors=True)
        torch.cuda.current_stream().wait_stream(s)
        e = (g, sx, sq, sc, sp, out, spec)
        _JC_CACHE[key] = e
        STATS['jc_caps'] += 1
    else:
        g, sx, sq, sc, sp, out, _ = e
        sx.copy_(x); sq.copy_(q); sc.copy_(com)
        if has_p: sp.copy_(previous_angle)
        STATS['jc_hits'] += 1
    g.replay()
    vals = tuple(None if t is None else t.clone() for t in out)
    if return_tensors: return vals
    return SimpleNamespace(**dict(zip(('structural','structural_jacobian','axis','axis_jacobian','anchors','valid'), vals)))

def evaluate_graph(spec, current, start, dt, target, target_rate, frozen_bound, derivatives, return_coordinates, raw_fn):
    if not _ok(current.axis):
        return raw_fn(spec, current, start, dt, target, target_rate, frozen_bound=frozen_bound,
                      derivatives=derivatives, return_coordinates=return_coordinates)
    has_fb = frozen_bound is not None
    key = (_spec_key(spec), current.axis.shape, current.axis.dtype, float(dt),
           has_fb, bool(derivatives), current.structural_jacobian is not None)
    e = _JE_CACHE.get(key)
    if e is None:
        if len(_JE_CACHE) >= 32: _JE_CACHE.clear()
        def _cp(ns):
            return SimpleNamespace(**{k: (None if v is None else v.clone()) for k, v in vars(ns).items()})
        scur, sstart = _cp(current), _cp(start)
        stgt, srate = target.clone(), target_rate.clone()
        sfb = frozen_bound.clone() if has_fb else None
        sen = spec.enabled.clone()
        sspec = SimpleNamespace(**{**vars(spec), 'enabled': sen})
        s = _stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            raw_fn(sspec, scur, sstart, dt, stgt, srate, frozen_bound=sfb, derivatives=derivatives, return_coordinates=False)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = raw_fn(sspec, scur, sstart, dt, stgt, srate, frozen_bound=sfb, derivatives=derivatives, return_coordinates=False)
        torch.cuda.current_stream().wait_stream(s)
        e = (g, scur, sstart, stgt, srate, sfb, sen, out, sspec)
        _JE_CACHE[key] = e
        STATS['je_caps'] += 1
    else:
        g, scur, sstart, stgt, srate, sfb, sen, out, _ = e
        sen.copy_(spec.enabled)
        for k, v in vars(current).items():
            if v is not None: getattr(scur, k).copy_(v)
        for k, v in vars(start).items():
            if v is not None: getattr(sstart, k).copy_(v)
        stgt.copy_(target); srate.copy_(target_rate)
        if has_fb: sfb.copy_(frozen_bound)
        STATS['je_hits'] += 1
    g.replay()
    res = {k: (None if v is None else v.clone()) for k, v in out.items()}
    if return_coordinates: res['coordinates'] = current
    return res
