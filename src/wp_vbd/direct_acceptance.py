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


def choose(scene, current, start, update, *, physics=None, context=None, move=None,
           stop_after_acceptance=False, has_advanced_seed=True, repair_inverse_mass=None,
           rigid_repair_inverse_mass=None, articulated_path=None, support_target=None, admit=None):
    if move is None:
        from .rigid_contact_solver import move
    extent = torch.cat((update[..., :3] / scene.length, update[..., 3:]), -1).norm(dim=-1)
    # One bounded trust scale per physical batch; no Python component loop.
    cap = (.1 / extent.amax(-1).clamp_min(.1)).detach()
    update = update * cap[:, None, None]
    rigid_start = getattr(context, 'rigid_start_geometry', None)
    motion_valid = torch.ones(len(start.x), device=start.x.device, dtype=torch.bool)
    if hasattr(scene, 'geometry_oracle'):
        from .contact_motion_step import proposal_scale
        motion_scale, motion_valid, _ = proposal_scale(scene, start, current, update, record_detail=rigid_start is None)
        update = update * motion_scale[:, None, None]
        if not has_advanced_seed:cap = cap * motion_scale
    elif physics is None:
        from .mixed_solver import geometry_scale
        geometric, motion_valid = geometry_scale(scene, current, update.detach())
        update = update * geometric[..., None]
    selected = torch.zeros_like(motion_valid)
    chosen = current
    used = start.x.new_zeros(len(start.x))
    old_overlap = None
    if context is not None:
        old_depth = (rigid_start[1][-1] if rigid_start is not None and current is rigid_start[0]
                     else contact_depth(scene, current, context.contacts))
        old_overlap = (old_depth - context.contacts.physical_margin[None]).clamp_min(0).detach()
        context.direct_repair_remaining = 4
        context.rigid_overlap_repair_sweeps = 0
    # Inference may skip trials that can no longer modify the accepted
    # output. Keep the exhaustive repair supervision for training/calibration.
    repairing = (context is not None and getattr(scene, 'learned_contact_repair', False)
                 and hasattr(context.contacts, 'self_snapshot'))
    skip_repair_trials = scene.metadata.get('skip_consumed_self_contact_rays', False)
    stop_after_acceptance = (stop_after_acceptance and (not repairing or skip_repair_trials)
                             and not torch.is_grad_enabled()
                             and not scene.metadata.get('evaluate_all_line_search_rays', False))
    # There is no material energy evaluation or hidden neural retry here.
    # Zero is only a rejected *correction*: the analytic seed has already
    # advanced the interval. It never turns a rejected physical seed into an
    # accepted step or counts a frozen old state as time advancement.
    if has_advanced_seed:alphas=(1.,.25,0.)
    else:
        smaller_ray=articulated_path is not None or rigid_repair_inverse_mass is not None
        alphas=(1.,.25,.0625) if smaller_ray else (1.,.25)
    trial_checks = [] if not has_advanced_seed else None
    for trials, alpha in enumerate(alphas, start=1):
        rigid_geometry = None
        trial = move(scene, current, update, torch.full_like(start.x[..., 0], alpha))
        if articulated_path is not None:
            from .joint_drive_readout import apply
            plan, before, after, carrier = articulated_path
            trial = apply(plan, before + alpha*cap[:,None]*(after-before), trial, carrier=carrier)
        if context is not None:
            from .self_contact_repair import candidate
            trial = candidate(scene, trial, context)
            if support_target is not None:
                from .inertial_motion_readout import support_volume
                trial = support_volume(scene,trial,start,context.contacts,support_target,context.dt)
        feasible = motion_valid
        checks = {} if trial_checks is not None else None
        if not has_advanced_seed:
            feasible = feasible & (cap > 0)
            checks.update(alpha=alpha, motion_ray=feasible)
        if physics is not None:
            trial, valid = physics.retract(scene, trial)
            feasible = feasible & valid
            if checks is not None:checks['retraction']=valid
            if hasattr(physics, 'proposal_domain'):
                path, domain = physics.proposal_domain(scene, current, trial)
            else:
                path = physics.path_feasible(scene, current, trial) if hasattr(physics, 'path_feasible') else None
                domain = physics.valid_state(scene, trial)
            if path is not None:
                feasible = feasible & path
                if checks is not None:checks['material_path']=path
            feasible = feasible & domain
            if checks is not None:checks['endpoint_domain']=domain
        elif hasattr(scene, 'joints'):
            from .mixed_physics import rod_domain
            feasible = feasible & rod_domain(scene, trial)
        if hasattr(scene, 'geometry_oracle'):
            inside = scene.geometry_oracle.motion(start, trial)[0]
            feasible = feasible & inside
            if checks is not None:checks['motion_envelope']=inside
        if old_overlap is not None and old_overlap.numel():
            if rigid_start is not None:
                rigid_geometry = context.contacts.geometry(scene, trial)
            depth = rigid_geometry[-1] if rigid_geometry is not None else contact_depth(scene, trial, context.contacts)
            overlap = (depth - context.contacts.physical_margin[None]).clamp_min(0)
            tolerance = float(scene.metadata.get('training_contact_tolerance_m', .002))
            # A seed already beyond tolerance may be improved/left intact,
            # but the network cannot introduce or deepen a large overlap.
            bound = old_overlap.clamp_min(tolerance) + scene.length * 1e-8
            overlap_ok = (overlap <= bound).all(-1)
            if checks is not None:
                amount,index=(overlap-bound).max(-1)
                checks.update(contact_overlap=overlap_ok,excess_overlap_m=amount.clamp_min(0),
                              worst_contact_owners=context.contacts.owners[index])
            if (repair_inverse_mass is not None and not bool(overlap_ok.all())
                    and bool(feasible.all())):
                from .inertial_motion_readout import separate_contacts
                for _ in range(2 if articulated_path is not None else 1):
                    trial = separate_contacts(scene,trial,context.contacts,overlap,bound,repair_inverse_mass)
                    overlap = (contact_depth(scene,trial,context.contacts)-context.contacts.physical_margin[None]).clamp_min(0.)
                    if bool((overlap<=bound).all()):break
                trial,valid = physics.retract(scene,trial)
                repaired_gap = (contact_depth(scene,trial,context.contacts)-context.contacts.physical_margin[None]).clamp_min(0.)
                overlap_ok = (repaired_gap <= bound).all(-1)
                feasible = (feasible & valid & physics.path_feasible(scene,current,trial)
                            & physics.valid_state(scene,trial) & scene.geometry_oracle.motion(start,trial)[0])
                checks.update(repaired_contact_overlap=overlap_ok,repair_domain=feasible,
                              repaired_excess_overlap_m=(repaired_gap-bound).amax(-1).clamp_min(0))
            if (rigid_repair_inverse_mass is not None and not bool(overlap_ok.all())
                    and bool(feasible.all())):
                from .rigid_contact_repair import correct_overlap
                repaired = False
                if (rigid_geometry is not None
                        and getattr(scene,'rigid_tangent_readout',None) is not None
                        and bool(((overlap-bound) <= .05*tolerance).all())):
                    from .rigid_contact_repair import repair_near_bound
                    light,light_geometry,light_overlap,sweeps=repair_near_bound(
                        scene,trial,context.contacts,rigid_geometry,overlap,bound,rigid_repair_inverse_mass,tolerance)
                    context.rigid_overlap_repair_sweeps+=sweeps
                    checks['near_bound_repair_sweeps']=sweeps
                    light_ok=(light_overlap<=bound).all(-1)
                    repaired=bool(light_ok.all())
                    if repaired:
                        trial,rigid_geometry,overlap,overlap_ok=light,light_geometry,light_overlap,light_ok
                if not repaired:
                    # Keep the general two-projection path for larger misses.
                    # Failed small projections leave the original ray intact.
                    for _ in range(2):
                        trial = correct_overlap(scene, trial, context.contacts, overlap, bound,
                                                rigid_repair_inverse_mass, maximum_travel=.5*tolerance,
                                                skeleton=rigid_geometry[2] if rigid_geometry is not None else None)
                        context.rigid_overlap_repair_sweeps += 1
                        if rigid_geometry is not None:
                            rigid_geometry = context.contacts.geometry(scene, trial)
                        depth = rigid_geometry[-1] if rigid_geometry is not None else contact_depth(scene, trial, context.contacts)
                        overlap = (depth - context.contacts.physical_margin[None]).clamp_min(0.)
                        overlap_ok = (overlap <= bound).all(-1)
                        if bool(overlap_ok.all()):
                            break
                feasible = feasible & scene.geometry_oracle.motion(start, trial)[0]
                checks.update(repaired_contact_overlap=overlap_ok, repair_domain=feasible,
                              repaired_excess_overlap_m=(overlap-bound).amax(-1).clamp_min(0))
            feasible = feasible & overlap_ok
        finite = torch.stack([torch.isfinite(v).flatten(1).all(-1) for v in (trial.x, trial.q)]).all(0)
        if admit is not None and bool((feasible & finite).all()):
            quality=admit(trial)
            feasible=feasible & quality
            if checks is not None:checks['steady_contact_quality']=quality
        if checks is not None:trial_checks.append({**checks, 'finite':finite})
        take = feasible & finite & ~selected
        chosen = State(torch.where(take[:, None, None], trial.x, chosen.x),
                       torch.where(take[:, None, None], trial.q, chosen.q), start.v, start.omega)
        used = torch.where(take, used.new_full(used.shape, alpha), used)
        selected = selected | take
        if alpha and stop_after_acceptance and bool(selected.all()):
            if rigid_geometry is not None:
                # The single-batch direct path exits on its first accepted ray.
                context.rigid_accepted_geometry = chosen, rigid_geometry
            break
    if context is not None:
        context.direct_geometric_trials = trials
        if not has_advanced_seed:
            context.direct_advance_scale = used * cap
            context.direct_trial_checks = trial_checks
    return chosen, selected, used


def residual_at_seed(scene, current, previous, tx, tq, dt, contact=None, *, include_material=True):
    from .force_features import material_residual
    with torch.no_grad():
        # Only first derivatives. Their VJP is explicitly frozen, matching
        # the baseline's declared residual-backward training approximation.
        state = current.detach()
        r = (material_residual(scene, state, previous.detach(), dt) if include_material
             else state.x.new_zeros(*state.x.shape[:2], 6))
        r[..., :3] += scene.mass[None, :, None] / dt**2 * (state.x - tx.detach())
        rotation = so3.matrix(state.q)
        inertia = rotation @ scene.inertia @ rotation.transpose(-1, -2) / dt**2
        angle = so3.log(so3.multiply(state.q, so3.conjugate(tq.detach())))
        r[..., 3:] += (inertia @ angle[..., None])[..., 0]
        if contact is not None:
            r = r + contact['residual'].detach()
        return r * scene.dof[None]
