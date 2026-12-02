"""Accepted VF/EE side memory for finite-overlap particle contact.

A small allowed overlap must not reverse a contact's restoring direction at
the next query. Remember the previous separating frame for persistent
interior features. Endpoint transitions and separated features use fresh
geometry. This is bounded contact history, not CCD or zero penetration.
"""
import torch

from .data import State

KEY='_self_contact_side_key'
NORMAL='_self_contact_side_normal'
INTERIOR='_self_contact_side_interior'
HISTORY_KEYS={KEY,NORMAL,INTERIOR}
EMPTY=torch.iinfo(torch.int64).max


def enabled(scene):
    value=scene.metadata.get('persistent_self_contact_sides',False)
    if type(value) is not bool:raise ValueError('Explicit Boolean self-contact side policy required')
    if value and getattr(scene,'self_contact_refresh_geometry',False):
        raise ValueError('Accepted side memory currently requires frozen self-contact witnesses')
    return value


def initial_history(state,capacity,*,compact=False):
    if len(state.x)!=1 or type(capacity) is not int or capacity<1:
        raise ValueError('One physical query and a positive side-history capacity required')
    slots=0 if compact else capacity
    return {KEY:torch.full((1,slots),EMPTY,dtype=torch.long,device=state.x.device),
        NORMAL:state.x.new_zeros(1,slots,3),
        INTERIOR:torch.zeros(1,slots,dtype=torch.bool,device=state.x.device)}


def ensure_history(scene,state):
    if state.history is None:raise ValueError('Accepted physical history required')
    capacity=scene.metadata['self_side_history_capacity']
    compact=scene.metadata.get('compact_self_contact_history',False)
    present=HISTORY_KEYS&state.history.keys()
    if not present:state.history.update(initial_history(state,capacity,compact=compact))
    elif present!=HISTORY_KEYS:raise ValueError('Partial self-contact side history')
    keys,normals,interior=(state.history[k] for k in (KEY,NORMAL,INTERIOR))
    if keys.ndim!=2:raise ValueError('Self-contact side-history layout changed')
    slots=keys.shape[1]
    if ((slots>capacity if compact else slots!=capacity) or keys.shape!=(1,slots)
            or keys.dtype!=torch.long or normals.shape!=(1,slots,3)
            or normals.dtype!=state.x.dtype or interior.shape!=(1,slots) or interior.dtype!=torch.bool):
        raise ValueError('Self-contact side-history layout changed')
    valid=keys!=EMPTY
    ordered=(keys[:,1:]>keys[:,:-1])|((keys[:,1:]==EMPTY)&(keys[:,:-1]==EMPTY))
    unit=(normals.square().sum(-1)-1).abs()<=1e-8
    if not bool(torch.isfinite(normals).all()&ordered.all()&((keys>=0)|~valid).all()&((~valid)|unit).all()):
        raise ValueError('Invalid canonical self-contact side history')


def compact_history(history):
    """Discard rows that cannot participate in next-step side continuity."""
    keep=history[INTERIOR][0]&(history[KEY][0]!=EMPTY)
    return {name:history[name][:,keep] for name in HISTORY_KEYS}


def base_view(state):
    return State(state.x,state.q,state.v,state.omega,
        {k:v for k,v in state.history.items() if k not in HISTORY_KEYS})


def interior_features(geometry):
    if geometry.kind==9:return (geometry.weights[:,0,:3]>1e-5).all(-1)
    return (torch.cat((geometry.weights[:,0,:2],geometry.weights[:,1,2:]),-1)>1e-5).all(-1)


@torch.no_grad()
def orient(pairs,geometry,history,*,particle_count,triangle_count,edge_count,release_distance,compact_capacity=None):
    """Prepare new history; the backend commits it only on accepted steps."""
    previous=history[KEY][0]
    capacity=len(previous) if compact_capacity is None else compact_capacity
    all_keys=[];all_normals=[];all_interior=[];held_count=previous.new_zeros(())
    for pair,g in zip(pairs,geometry):
        keys=(pair[:,0]*triangle_count+pair[:,1] if g.kind==9 else
            particle_count*triangle_count+pair[:,0]*edge_count+pair[:,1])
        inside=interior_features(g)
        if len(keys) and len(previous):
            indices=torch.searchsorted(previous,keys).clamp_max(len(previous)-1)
            matched=previous[indices]==keys
            old=history[NORMAL][0,indices]
            persistent=matched&inside&history[INTERIOR][0,indices]&(g.distance<=release_distance)
            reversed_normal=(g.normal*old).sum(-1)<-.5
            touching=g.distance<=1e-12
            held=persistent&(reversed_normal|touching)
            g.normal=torch.where(held[:,None],old,g.normal)
            g.separating_axis=torch.where(held[:,None],old,g.separating_axis)
            split=3 if g.kind==9 else 2
            projection=(g.reference*g.separating_axis[:,None]).sum(-1)
            gap=projection[:,split:].amin(-1)-projection[:,:split].amax(-1)
            slack=64*torch.finfo(g.reference.dtype).eps*g.reference.abs().amax((-1,-2)).clamp_min(1.)
            g.separation_lower_bound=torch.where(held,(gap-slack).clamp_min(0),g.separation_lower_bound)
            held_count+=held.sum()
        all_keys.append(keys);all_normals.append(g.separating_axis);all_interior.append(inside)
    keys=torch.cat(all_keys);normals=torch.cat(all_normals);inside=torch.cat(all_interior)
    if len(keys)>capacity:raise ValueError('Side-history capacity exceeded; no partial history is admissible')
    order=keys.argsort();keys=keys[order]
    if len(keys)>1 and bool((keys[1:]<=keys[:-1]).any()):raise ValueError('Duplicate self-contact side keys')
    if compact_capacity is not None:
        retained=torch.where(inside[order])[0]
        return {KEY:keys[retained][None],NORMAL:normals[order[retained]][None],
            INTERIOR:torch.ones_like(retained,dtype=torch.bool)[None]},held_count
    result={KEY:torch.full_like(history[KEY],EMPTY),NORMAL:torch.zeros_like(history[NORMAL]),
        INTERIOR:torch.zeros_like(history[INTERIOR])}
    result[KEY][0,:len(keys)]=keys
    result[NORMAL][0,:len(keys)]=normals[order]
    result[INTERIOR][0,:len(keys)]=inside[order]
    return result,held_count
