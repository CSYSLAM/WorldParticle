"""Bounded geometric acceptance for a direct learned response, without merit."""
import torch

from .data import State
from . import math3d as so3


def contact_depth(scene, state, contacts):
    if hasattr(contacts, 'depth'):
        return contacts.depth(scene, state)
    if hasattr(contacts, 'base'):
        base = contact_depth(scene, state, contacts.base)
        self_rows = contacts.self_contacts
        distance = self_rows.geometry(state, scene.body_com, jacobian=False)[-1]
        return torch.cat((base, self_rows.margin[None] - distance), -1)
    if hasattr(contacts, 'soft'):
        rigid = contacts.rigid.geometry(scene, state)[-1]
        soft = contacts.soft.geometry(state, scene.body_com, jacobian=False)[-1]
        return torch.cat((rigid, soft), -1)
    return contacts.geometry(scene, state)[-1]


def choose(scene, current, start, update, *, physics=None, context=None, move=None):
    if move is None:
        from .rigid_contact_solver import move
    extent = torch.cat((update[..., :3] / scene.length, update[..., 3:]), -1).norm(dim=-1)
    # One bounded trust scale per physical batch; no Python component loop.
    cap = (.1 / extent.amax(-1).clamp_min(.1)).detach()
    update = update * cap[:, None, None]
    motion_valid = torch.ones(len(start.x), device=start.x.device, dtype=torch.bool)
    if hasattr(scene, 'geometry_oracle'):
        from .contact_motion_step import proposal_scale
        motion_scale, motion_valid, _ = proposal_scale(scene, start, current, update)
        update = update * motion_scale[:, None, None]
    elif physics is None:
        from .mixed_solver import geometry_scale
        geometric, motion_valid = geometry_scale(scene, current, update.detach())
        update = update * geometric[..., None]
    selected = torch.zeros_like(motion_valid)
    chosen = current
    used = start.x.new_zeros(len(start.x))
    old_overlap = None
    if context is not None:
        old_overlap = (contact_depth(scene, current, context.contacts) - context.contacts.physical_margin[None]).clamp_min(0).detach()
        context.direct_repair_remaining = 4
    # Every trial is accounted for, including failures; there is no complete
    # material energy/search evaluation and no hidden neural retry here.
    # Zero is only a rejected *correction*: the analytic seed has already
    # advanced the interval. It never turns a rejected physical seed into an
    # accepted step or counts a frozen old state as time advancement.
    for alpha in (1., .25, 0.):
        trial = move(scene, current, update, torch.full_like(start.x[..., 0], alpha))
        if context is not None:
            from .self_contact_repair import candidate
            trial = candidate(scene, trial, context)
        feasible = motion_valid
        if physics is not None:
            trial, valid = physics.retract(scene, trial)
            feasible = feasible & valid
            if hasattr(physics, 'path_feasible'):
                feasible = feasible & physics.path_feasible(scene, current, trial)
            feasible = feasible & physics.valid_state(scene, trial)
        elif hasattr(scene, 'joints'):
            from .mixed_physics import rod_domain
            feasible = feasible & rod_domain(scene, trial)
        if hasattr(scene, 'geometry_oracle'):
            feasible = feasible & scene.geometry_oracle.motion(start, trial)[0]
        if old_overlap is not None and old_overlap.numel():
            overlap = (contact_depth(scene, trial, context.contacts) - context.contacts.physical_margin[None]).clamp_min(0)
            tolerance = float(scene.metadata.get('training_contact_tolerance_m', .002))
            # A seed already beyond tolerance may be improved/left intact,
            # but the network cannot introduce or deepen a large overlap.
            bound = old_overlap.clamp_min(tolerance) + scene.length * 1e-8
            feasible = feasible & (overlap <= bound).all(-1)
        finite = torch.stack([torch.isfinite(v).flatten(1).all(-1) for v in (trial.x, trial.q)]).all(0)
        take = feasible & finite & ~selected
        chosen = State(torch.where(take[:, None, None], trial.x, chosen.x),
                       torch.where(take[:, None, None], trial.q, chosen.q), start.v, start.omega)
        used = torch.where(take, used.new_full(used.shape, alpha), used)
        selected = selected | take
    return chosen, selected, used


def residual_at_seed(scene, current, previous, tx, tq, dt, contact=None):
    from .force_features import material_residual
    with torch.no_grad():
        # Only first derivatives. Their VJP is explicitly frozen, matching
        # the baseline's declared residual-backward training approximation.
        state = current.detach()
        r = material_residual(scene, state, previous.detach(), dt)
        r[..., :3] += scene.mass[None, :, None] / dt**2 * (state.x - tx.detach())
        rotation = so3.matrix(state.q)
        inertia = rotation @ scene.inertia @ rotation.transpose(-1, -2) / dt**2
        angle = so3.log(so3.multiply(state.q, so3.conjugate(tq.detach())))
        r[..., 3:] += (inertia @ angle[..., None])[..., 0]
        if contact is not None:
            r = r + contact['residual'].detach()
        return r * scene.dof[None]
