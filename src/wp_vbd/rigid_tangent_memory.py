"""Accepted rigid-contact forces, geometrically matched and Coulomb bounded.

Carries force only: no stored pose constraint, attachment or zero-slip rule.
Shape-pair buckets avoid a dense matrix across unrelated contact manifolds.
"""
import torch

from .rigid_contact_rows import project_disk

HISTORY_KEYS = {'rigid_contact_shapes', 'rigid_contact_anchors',
                'rigid_contact_normal', 'rigid_contact_tangent'}


def initial_history(state, capacity):
    if len(state.x) != 1 or capacity < 1:
        raise ValueError('One native contact batch and positive history capacity required')
    return dict(rigid_contact_shapes=torch.full((1, capacity, 2), -1, device=state.x.device, dtype=torch.long),
                rigid_contact_anchors=state.x.new_zeros(1, capacity, 2, 3),
                rigid_contact_normal=state.x.new_zeros(1, capacity, 3),
                rigid_contact_tangent=state.x.new_zeros(1, capacity, 3))


def ensure_history(state, capacity):
    missing = HISTORY_KEYS - set(state.history)
    if missing:
        if missing != HISTORY_KEYS:
            raise ValueError('Partial rigid friction history is not admissible')
        state.history.update(initial_history(state, capacity))
    for key in HISTORY_KEYS:
        value = state.history[key]
        shape = (1, capacity, 2) if key.endswith('shapes') else (1, capacity, 2, 3) if key.endswith('anchors') else (1, capacity, 3)
        if value.shape != shape:
            raise ValueError('Invalid rigid friction history shape: ' + key)
        if key.endswith('shapes'):
            if value.dtype != torch.long:
                raise ValueError('Rigid friction shape IDs must be integers')
        elif not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError('Finite rigid friction history required: ' + key)


def canonical(contacts):
    reverse = contacts.shapes[:, 0] > contacts.shapes[:, 1]
    shapes = torch.where(reverse[:, None], contacts.shapes.flip(-1), contacts.shapes)
    anchors = contacts.points + contacts.offsets
    anchors = torch.where(reverse[:, None, None], anchors.flip(1), anchors)
    sign = torch.where(reverse, -1., 1.).to(contacts.normal)
    return shapes, anchors, contacts.normal * sign[:, None], sign


def match_force(contacts, history, load, mu, *, radius=.008):
    rows = len(contacts.shapes)
    if rows > history['rigid_contact_shapes'].shape[1]:
        raise ValueError('Rigid friction history capacity overflow')
    zero = load.new_zeros(1, rows, 3)
    if not rows:
        return zero
    shapes, anchors, normal, sign = canonical(contacts)
    old_shapes = history['rigid_contact_shapes'][0]
    live = (old_shapes >= 0).all(-1)
    slots = torch.where(live)[0]
    if not len(slots):
        return zero
    base = torch.maximum(shapes.max(), old_shapes[live].max()) + 1
    old_key = old_shapes[slots, 0] * base + old_shapes[slots, 1]
    keys, order = old_key.sort(stable=True)
    slots = slots[order]
    query = shapes[:, 0] * base + shapes[:, 1]
    first = torch.searchsorted(keys, query)
    last = torch.searchsorted(keys, query, right=True)
    result = zero[0].clone()
    # Keep temporary pair expansions bounded even for unusually large
    # manifolds. No candidates are truncated or silently dropped.
    matches = []
    costs = []
    current_ids = []
    with torch.no_grad():
        old_anchor = history['rigid_contact_anchors'][0]
        old_normal = history['rigid_contact_normal'][0]
        for begin in range(0, rows, 128):
            end = min(rows, begin + 128)
            count = last[begin:end] - first[begin:end]
            current = torch.arange(begin, end, device=load.device).repeat_interleave(count)
            offset = count.cumsum(0) - count
            indices = first[current] + torch.arange(len(current), device=load.device) - offset.repeat_interleave(count)
            old = slots[indices]
            distance = (anchors[current] - old_anchor[old]).square().sum(-1)
            alignment = (normal[current] * old_normal[old]).sum(-1)
            valid = (distance < radius**2).all(-1) & (alignment > .85)
            matches.append(old[valid])
            current_ids.append(current[valid])
            costs.append(distance[valid].sum(-1) / radius**2 + .1 * (1 - alignment[valid]))
        old = torch.cat(matches)
        current = torch.cat(current_ids)
        cost = torch.cat(costs)
        if not len(old):
            return zero
        best_cost = load.new_full((rows,), float('inf'))
        best_cost.scatter_reduce_(0, current, cost, reduce='amin', include_self=True)
        eligible = cost == best_cost[current]
        best_old = torch.full((rows,), len(old_shapes), device=load.device, dtype=torch.long)
        best_old.scatter_reduce_(0, current, torch.where(eligible, old, len(old_shapes)), reduce='amin', include_self=True)
        eligible &= old == best_old[current]
        per_old = load.new_full((len(old_shapes),), float('inf'))
        per_old.scatter_reduce_(0, old, torch.where(eligible, cost, float('inf')), reduce='amin', include_self=True)
        eligible &= cost == per_old[old]
        tie = torch.full((len(old_shapes),), rows, device=load.device, dtype=torch.long)
        tie.scatter_reduce_(0, old, torch.where(eligible, current, rows), reduce='amin', include_self=True)
        eligible &= current == tie[old]
        current, old = current[eligible], old[eligible]
    carried = history['rigid_contact_tangent'][0, old].to(load)
    carried = carried - (carried * normal[current]).sum(-1, keepdim=True) * normal[current]
    carried = project_disk(carried, (mu * load[0].clamp_min(0))[current])
    result = result.index_copy(0, current, carried * sign[current, None])
    return result[None]


def commit(contacts, tangent, accepted, history, *, differentiable=False):
    if not bool(accepted.all()):
        return {key: history[key].clone() for key in HISTORY_KEYS}
    shapes, anchors, normal, sign = canonical(contacts)
    capacity = history['rigid_contact_shapes'].shape[1]
    rows = len(shapes)
    if rows > capacity:
        raise ValueError('Rigid friction history capacity overflow')
    result = {key: torch.zeros_like(history[key]) for key in HISTORY_KEYS}
    result['rigid_contact_shapes'].fill_(-1)
    result['rigid_contact_shapes'][0, :rows] = shapes
    result['rigid_contact_anchors'][0, :rows] = anchors
    result['rigid_contact_normal'][0, :rows] = normal
    value = (tangent if differentiable else tangent.detach())[0] * sign[:, None]
    value = value - (value * normal).sum(-1, keepdim=True) * normal
    result['rigid_contact_tangent'][0, :rows] = value
    return result
