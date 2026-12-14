from . import rigid_super_graph as _rsg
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


@torch.no_grad()
def _accepted_shell_transport(scene, physics, context, path_reference, start, chosen, selected, bound,
                              repair_inverse_mass):
    from .shell_contact_stability import project_shell_contact_transport

    contacts = context.contacts
    candidate = chosen
    shift = scene.metadata.get('balance_shell_jaw_pressure_m')
    if shift is not None:
        from .shell_contact_stability import balance_shell_jaw_pressure

        candidate = balance_shell_jaw_pressure(scene, chosen, contacts, shift)
    corrected = candidate
    if scene.metadata.get('project_shell_contact_transport', False):
        corrected = project_shell_contact_transport(scene, path_reference, candidate, contacts, selected, context.dt)
    if corrected is chosen:
        return chosen, None
    gap = (contact_depth(scene, corrected, contacts) - contacts.physical_margin[None]).clamp_min(0.)
    if (scene.metadata.get('coupled_shell_contact_load', False) and repair_inverse_mass is not None
            and not bool((gap <= bound).all())):
        from .inertial_motion_readout import separate_contacts

        shell_inverse = repair_inverse_mass * (scene.kind == 1)[None, :, None, None]
        band = scene.metadata.get('contact_repair_approach_m', 5e-5)
        # A tangent correction can load neighboring normal rows.
        for _ in range(2):
            if not bool(((gap - bound) <= band).all()):
                break
            corrected = separate_contacts(scene, corrected, contacts, gap, bound, shell_inverse,
                                          shallow_band=band, coupled_iterations=24)
            gap = (contact_depth(scene, corrected, contacts) - contacts.physical_margin[None]).clamp_min(0.)
            if bool((gap <= bound).all()):
                break
    checked = ((gap <= bound).all(-1) & physics.path_feasible(scene, path_reference, corrected)
               & physics.valid_state(scene, corrected) & scene.geometry_oracle.motion(start, corrected)[0])
    return corrected, checked


def choose(scene, current, start, update, *, physics=None, context=None, move=None,
           stop_after_acceptance=False, has_advanced_seed=True, repair_inverse_mass=None,
           rigid_repair_inverse_mass=None, articulated_path=None, support_target=None, material_plan=None, admit=None):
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
        context.direct_repair_clustered_finish = False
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
    shell_retry = repairing and scene.metadata.get('follow_shell_boundary_carrier', False)
    if has_advanced_seed:alphas=(1.,.25,0.)
    else:
        smaller_ray=articulated_path is not None or rigid_repair_inverse_mass is not None or shell_retry
        alphas=(1.,.25,.0625) if smaller_ray else (1.,.25)
    recovery_rays = (shell_retry and not has_advanced_seed and not torch.is_grad_enabled()
                     and scene.metadata.get('shell_retry_coupled_domain', False))
    if recovery_rays:
        alphas += (.5, .125, .03125)
    trial_checks = [] if not has_advanced_seed else None
    retry_shell = scene.metadata.get('retry_near_shell_overlap_m')
    final_self_contact_sweeps = scene.metadata.get('final_self_contact_sweeps', 0)
    near_shell_trials = []
    path_reference = current
    if (not has_advanced_seed and repairing and len(scene.fixed_particle_ids)):
        # Imposed pin targets are already present in the proposal anchor.
        # The physical path starts at the last accepted pin positions.
        path_reference = context.material_start
    shell_box_guard = not has_advanced_seed and hasattr(scene, 'pinned_shell_box')
    if shell_box_guard:
        from .shell_contact_stability import box_sheet_gap, separate_box_from_sheet
        shell_box_owner, _, _, _, upward = scene.pinned_shell_box
        allowance = scene.pinned_shell_box_allowance
        accepted_lift = torch.zeros_like(used)
    rigid_table_guard = not has_advanced_seed and hasattr(scene, 'rigid_table_support')
    if rigid_table_guard:
        table_owner, *_, table_up, _ = scene.rigid_table_support
        accepted_table_lift = torch.zeros_like(used)
    area_floor = scene.metadata.get('shell_minimum_area_ratio')
    loaded_floor = scene.metadata.get('loaded_shell_minimum_area_ratio')
    if loaded_floor is not None and context is not None and not has_advanced_seed:
        from .shell_contact_stability import shell_receives_free_payload

        owner = scene.metadata['passive_support_momentum_owner']
        if shell_receives_free_payload(scene, start, context.contacts, owner):
            area_floor = loaded_floor
    protected_area_vertices = None
    if area_floor is not None and not has_advanced_seed and scene.metadata.get('protect_loaded_shell_area', False):
        from .shell_contact_stability import loaded_driven_shell_vertices

        protected_area_vertices = loaded_driven_shell_vertices(scene, start, context.contacts)
    trials = 0
    for alpha in (tuple(a for a in alphas if a in (1.0, 0.25)) if (torch.cuda.is_current_stream_capturing() or _rsg.IN_SUPER_GRAPH) else alphas):
        extra_ray = recovery_rays and alpha in (.5, .125, .03125)
        if extra_ray and bool(selected.all()):
            break
        trials += 1
        rigid_geometry = None
        if shell_retry and (alpha == .0625 or extra_ray) and not torch.is_grad_enabled():
            # Reserve a local projection for the conservative final ray.
            # An earlier ray can spend the shared budget on unrelated rows.
            extra = scene.metadata.get('shell_retry_repair_sweeps', 0)
            if extra:
                context.direct_repair_sweeps = extra
                context.direct_repair_remaining = max(context.direct_repair_remaining, extra)
                context.direct_repair_local_relaxation = scene.metadata.get('shell_retry_local_relaxation', False)
                context.direct_repair_sparse_finish = scene.metadata.get('shell_retry_sparse_finish', False)
        trial = move(scene, current, update, torch.full_like(start.x[..., 0], alpha))
        if articulated_path is not None:
            from .joint_drive_readout import apply
            plan, before, after, carrier = articulated_path
            trial_chart = before + alpha*cap[:,None]*(after-before)
            trial = apply(plan, trial_chart, trial, carrier=carrier)
        if not has_advanced_seed and scene.metadata.get('follow_shell_boundary_carrier', False):
            from .shell_contact_stability import follow_boundary_carrier
            trial = follow_boundary_carrier(scene, start, trial)
        principal_limit = scene.metadata.get('shell_principal_stretch_limit')
        if principal_limit is not None and not has_advanced_seed:
            from .shell_contact_stability import limit_principal_stretch
            trial = limit_principal_stretch(scene, start, trial, principal_limit,
                minimum_stretch=scene.metadata.get('shell_principal_minimum_stretch'),
                sweeps=scene.metadata.get('shell_principal_stretch_sweeps', 4),
                motion_envelope=scene.metadata.get('shell_principal_motion_envelope', False))
        shell_limit = scene.metadata.get('shell_edge_stretch_limit')
        if shell_limit is not None and not has_advanced_seed:
            from .shell_contact_stability import limit_extension
            trial = limit_extension(scene, start, trial, shell_limit,
                                    sweeps=scene.metadata.get('shell_edge_stretch_sweeps',3),
                                    follow_pins=scene.metadata.get('shell_edge_follow_pins',False))
        if area_floor is not None and not has_advanced_seed:
            from .shell_contact_stability import limit_area_collapse
            reference = start.x if protected_area_vertices is not None else None
            trial = limit_area_collapse(scene, trial, area_floor, protected=protected_area_vertices, reference=reference)
        if context is not None:
            from .self_contact_repair import candidate
            trial = candidate(scene, trial, context)
            if support_target is not None:
                from .inertial_motion_readout import support_volume
                trial = support_volume(scene,trial,start,context.contacts,support_target,context.dt,
                                       include_moving_contact=material_plan is not None)
        if hasattr(scene, 'shell_static_box') and not has_advanced_seed:
            from .shell_contact_stability import project_static_box_contact
            trial = project_static_box_contact(scene, start, trial)
        if material_plan is not None:
            from .volumetric_response import bound_deformation
            trial, _, _, _ = bound_deformation(scene, current, trial, None, material_plan)
        feasible = motion_valid
        if shell_box_guard:
            if scene.metadata.get('bound_supported_box_transport', False):
                from .shell_contact_stability import bound_supported_box_transport
                trial = bound_supported_box_transport(scene, start, trial, context.contacts, context.dt)
            original_height = trial.x[:, shell_box_owner] @ upward
            trial, shell_box_valid = separate_box_from_sheet(
                scene, trial, allowance, rigid_contacts=context.contacts.rigid)
            box_lift = (trial.x[:, shell_box_owner] @ upward) - original_height
            feasible = feasible & shell_box_valid
        if rigid_table_guard:
            from .rigid_support_readout import project_table_support

            incoming_height = trial.x[:, table_owner] @ table_up
            trial, rigid_table_valid = project_table_support(scene, trial)
            table_lift = (trial.x[:, table_owner] @ table_up) - incoming_height
            feasible = feasible & rigid_table_valid
        checks = {} if trial_checks is not None else None
        if not has_advanced_seed:
            feasible = feasible & (cap > 0)
            checks.update(alpha=alpha, motion_ray=feasible)
        if physics is not None:
            trial, valid = physics.retract(scene, trial)
            feasible = feasible & valid
            if checks is not None:checks['retraction']=valid
            if hasattr(physics, 'proposal_checks'):
                path, domain, contact = physics.proposal_checks(scene, path_reference, trial)
                endpoint_checks = None
                if repairing and checks is not None:
                    endpoint_checks = getattr(context.contacts.self_snapshot, 'endpoint_self_checks', {})
                if (final_self_contact_sweeps and alpha == alphas[-1]
                        and not torch.is_grad_enabled() and endpoint_checks
                        and bool((path & domain & ~endpoint_checks['oriented_overlap_bound']).all())):
                    # Earlier candidate rays share the ordinary repair budget.
                    # Reserve a local solve for a remaining oriented violation
                    # on the smallest ray, with the same geometry and limits.
                    context.direct_repair_sweeps = final_self_contact_sweeps
                    context.direct_repair_remaining = final_self_contact_sweeps
                    context.direct_repair_local_relaxation = True
                    context.direct_repair_sparse_finish = True
                    context.direct_repair_clustered_finish = True
                    trial = candidate(scene, trial, context)
                    path, domain, contact = physics.proposal_checks(scene, path_reference, trial)
                    endpoint_checks = context.contacts.self_snapshot.endpoint_self_checks
                coupled_retry = (shell_retry and alpha < 1. and not torch.is_grad_enabled()
                                 and scene.metadata.get('shell_retry_coupled_domain', False))
                if (coupled_retry and not bool((path & domain & contact).all())
                        and (alpha == .0625 or extra_ray or bool((path & domain).all()))):
                    from .shell_contact_stability import limit_area_collapse, limit_principal_stretch, repair_shell_path_area

                    recovery_sweeps = scene.metadata.get('shell_retry_repair_sweeps') or scene.contact_repair_sweeps
                    context.direct_repair_sweeps = recovery_sweeps
                    context.direct_repair_local_relaxation = scene.metadata.get('shell_retry_local_relaxation', False)
                    context.direct_repair_sparse_finish = scene.metadata.get('shell_retry_sparse_finish', False)
                    for _ in range(3 if alpha == .0625 else 2):
                        admission_stretch = scene.metadata.get('shell_admission_maximum_stretch')
                        if admission_stretch is not None and not bool(domain.all()):
                            trial = limit_principal_stretch(
                                scene, start, trial, .98 * admission_stretch,
                                sweeps=scene.metadata.get('shell_principal_stretch_sweeps', 4),
                                motion_envelope=True, single_corner_repair=True)
                        if not bool(domain.all()) and area_floor is not None:
                            trial = limit_area_collapse(scene, trial, area_floor)
                        if not bool((path & domain).all()):
                            trial = repair_shell_path_area(scene, path_reference, trial)
                        context.direct_repair_clustered_finish = True
                        context.direct_repair_remaining = recovery_sweeps
                        trial = candidate(scene, trial, context)
                        crossing_guard = getattr(scene, 'shell_crossing_guard', None)
                        if crossing_guard is not None and not bool(contact.all()):
                            trial = crossing_guard.repair(scene, path_reference, trial)
                        path, domain, contact = physics.proposal_checks(scene, path_reference, trial)
                        if endpoint_checks is not None:
                            endpoint_checks = getattr(context.contacts.self_snapshot, 'endpoint_self_checks', {})
                        if (crossing_guard is not None and scene.metadata.get('shell_crossing_transport_recovery', False)
                                and bool((path & domain & ~contact).all())):
                            previously_separated = crossing_guard.local_separation_cleared
                            for local in crossing_guard.crossing_transport_candidates(
                                    scene, path_reference, trial, exhausted=alpha == alphas[-1]):
                                local_path, local_domain, local_contact = physics.proposal_checks(scene, path_reference, local)
                                separated = crossing_guard.local_separation_cleared > previously_separated
                                if (separated and scene.metadata.get('repair_oriented_crossing_separation', False)
                                        and bool((local_path & local_domain & ~local_contact).all())):
                                    # The separated faces can still violate an incoming
                                    # oriented witness. Reuse the existing contact repair
                                    # and admit it only if both contact checks agree.
                                    remaining = context.direct_repair_remaining
                                    context.direct_repair_remaining = min(8, recovery_sweeps)
                                    try:
                                        local = candidate(scene, local, context)
                                    finally:
                                        context.direct_repair_remaining = remaining
                                    local_path, local_domain, local_contact = physics.proposal_checks(
                                        scene, path_reference, local)
                                    scene.metadata['oriented_crossing_repair_attempts'] += 1
                                    scene.metadata['oriented_crossing_repair_cleared'] += int(
                                        bool((local_path & local_domain & local_contact).all()))
                                if bool((local_path & local_domain & local_contact).all()):
                                    trial, path, domain, contact = local, local_path, local_domain, local_contact
                                    if endpoint_checks is not None:
                                        endpoint_checks = context.contacts.self_snapshot.endpoint_self_checks
                                    break
                        if bool((path & domain & contact).all()):
                            break
                if (not shell_retry and not torch.is_grad_enabled()
                        and scene.metadata.get('shell_crossing_transport_recovery', False)
                        and endpoint_checks is not None
                        and endpoint_checks.get('triangle_crossing_bound') is not None
                        and bool((path & domain & ~contact).all())):
                    guard = scene.shell_crossing_guard
                    separated = guard.repair(scene, path_reference, trial)
                    local_path, local_domain, local_contact = physics.proposal_checks(scene, path_reference, separated)
                    if not bool((local_path & local_domain & local_contact).all()):
                        for local in guard.crossing_transport_candidates(
                                scene, path_reference, trial, extra_rings=2, exhausted=alpha == alphas[-1]):
                            local_path, local_domain, local_contact = physics.proposal_checks(scene, path_reference, local)
                            if bool((local_path & local_domain & local_contact).all()):
                                separated = local
                                break
                    if bool((local_path & local_domain & local_contact).all()):
                        trial, path, domain, contact = separated, local_path, local_domain, local_contact
                        endpoint_checks = context.contacts.self_snapshot.endpoint_self_checks
                if (extra_ray and alpha == alphas[-1] and scene.metadata.get('separated_self_contact_paths', False)
                        and bool((path & domain & ~contact).all())):
                    contact = physics.certify_separated_endpoint(scene, trial)
                    if checks is not None:
                        checks['separated_endpoint_certificate'] = contact
                feasible = feasible & contact
                if checks is not None:
                    checks['self_contact'] = contact
                    if endpoint_checks is not None:
                        checks.update(endpoint_checks)
            else:
                path = physics.path_feasible(scene, path_reference, trial) if hasattr(physics, 'path_feasible') else None
                domain = physics.valid_state(scene, trial)
            if path is not None:
                feasible = feasible & path
                if checks is not None:checks['material_path']=path
            feasible = feasible & domain
            if checks is not None:
                checks['endpoint_domain'] = domain
                if alpha == .0625 and shell_retry and not bool(domain.all()):
                    faces = scene.triangles
                    vertices = trial.x[:, faces]
                    edges = (vertices[:, :, 1:] - vertices[:, :, :1]).transpose(-1, -2)
                    first, second = (edges @ scene.tri_Dm).unbind(-1)
                    first_length, second_length = first.square().sum(-1), second.square().sum(-1)
                    shear = (first * second).sum(-1)
                    largest = .5 * (first_length + second_length +
                                    ((first_length - second_length).square() + 4. * shear.square()).sqrt())
                    stretch, maximum_face = largest.sqrt().max(-1)
                    minimum, minimum_face = torch.linalg.cross(first, second).norm(dim=-1).min(-1)
                    checks.update(maximum_shell_stretch=stretch, maximum_shell_stretch_owners=faces[maximum_face],
                                  minimum_shell_area_ratio=minimum, minimum_shell_area_owners=faces[minimum_face])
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
            explicit_tolerance = scene.metadata.get('learned_overlap_limit_m')
            tolerance = (float(scene.metadata.get('training_contact_tolerance_m', .002))
                         if explicit_tolerance is None else explicit_tolerance)
            if material_plan is not None and explicit_tolerance is None and 'learned_volume_floor' not in scene.metadata:
                # Shape-preserving repair can leave a submillimeter residual.
                # Use an absolute allowance so it cannot accumulate per step.
                tolerance += min(.0001, .05 * tolerance)
            # A seed already beyond tolerance may be improved/left intact,
            # but the network cannot introduce or deepen a large overlap.
            bound = old_overlap.clamp_min(tolerance)
            floor_limit = scene.metadata.get('material_floor_overlap_limit_m')
            if floor_limit is not None and hasattr(context.contacts, 'soft'):
                world_soft = (context.contacts.source_kind == 1) & (context.contacts.owners[:, 0] == scene.world)
                bound = torch.where(world_soft[None], old_overlap.clamp_min(floor_limit), bound)
            jaw_limit = scene.metadata.get('material_jaw_overlap_limit_m')
            if jaw_limit is not None:
                jaws = scene.material_momentum_geometry['jaws']
                on_jaw = (context.contacts.owners[:, :1] == jaws).any(-1)
                soft_jaw = (context.contacts.source_kind == 1) & on_jaw
                bound = torch.where(soft_jaw[None], old_overlap.clamp_min(jaw_limit), bound)
            passive_limit = scene.metadata.get('material_passive_rigid_overlap_limit_m')
            if passive_limit is not None and hasattr(context.contacts, 'soft'):
                from .actuated_response import actuated_nodes

                carrier = context.contacts.owners[:, 0].clamp_min(0)
                passive = (scene.body & scene.movable & ~actuated_nodes(scene))[carrier]
                interface = (context.contacts.source_kind == 1) & passive
                bound = torch.where(interface[None], old_overlap.clamp_min(passive_limit), bound)
            bound = bound + scene.length * 1e-8
            overlap_ok = (overlap <= bound).all(-1)
            if checks is not None:
                amount,index=(overlap-bound).max(-1)
                checks.update(contact_overlap=overlap_ok,excess_overlap_m=amount.clamp_min(0),
                              worst_contact_owners=context.contacts.owners[index])
            drive_packet = getattr(context, 'shell_drive_packet', None)
            if (drive_packet is not None and retry_shell is not None
                    and not bool(overlap_ok.all()) and bool(feasible.all())
                    and bool(((overlap - bound) <= retry_shell).all())):
                from .joint_drive_readout import separate_shell_and_drives

                local, local_gap, chart = trial, overlap, trial_chart
                for _ in range(2):
                    corrected, chart = separate_shell_and_drives(
                        scene, local, context.contacts, local_gap - bound, chart, drive_packet, carrier,
                        context.dt, retry_shell)
                    if corrected is local:
                        break
                    local = corrected
                    local_gap = (contact_depth(scene, local, context.contacts)
                                 - context.contacts.physical_margin[None]).clamp_min(0.)
                    if bool((local_gap <= bound).all()):
                        break
                local, valid = physics.retract(scene, local)
                local_gap = (contact_depth(scene, local, context.contacts)
                             - context.contacts.physical_margin[None]).clamp_min(0.)
                admissible = ((local_gap <= bound).all(-1) & valid & physics.path_feasible(scene, path_reference, local)
                              & physics.valid_state(scene, local) & scene.geometry_oracle.motion(start, local)[0])
                checks['coupled_shell_drive_repair_accepted'] = admissible
                if bool(admissible.all()):
                    trial, overlap, overlap_ok = local, local_gap, admissible
            if (not has_advanced_seed and retry_shell is not None and repair_inverse_mass is not None and not len(scene.tets)
                    and not bool(overlap_ok.all()) and bool(feasible.all())
                    and bool(((overlap - bound) <= retry_shell).all())):
                from .inertial_motion_readout import separate_contacts

                shell_inverse = repair_inverse_mass * (scene.kind == 1)[None, :, None, None]
                if bool(((overlap - bound) <= min(retry_shell, 5e-5)).all()):
                    local, local_overlap = trial, overlap
                    # Resolve only rows that exceed their bound. A general
                    # projection can move neighboring shallow contacts
                    # farther than the original violation.
                    for _ in range(12):
                        local = separate_contacts(scene, local, context.contacts, local_overlap, bound,
                                                  shell_inverse, focus_worst=True, target_clearance=1e-7)
                        local_overlap = (contact_depth(scene, local, context.contacts)
                                         - context.contacts.physical_margin[None]).clamp_min(0.)
                        if bool((local_overlap <= bound).all()):
                            break
                    local_ok = ((local_overlap <= bound).all(-1) & physics.path_feasible(scene, path_reference, local)
                                & physics.valid_state(scene, local) & scene.geometry_oracle.motion(start, local)[0])
                    checks['single_witness_repair_accepted'] = local_ok
                    if bool(local_ok.all()):
                        trial, overlap, overlap_ok = local, local_overlap, local_ok
                if not bool(overlap_ok.all()):
                    local = separate_contacts(scene, trial, context.contacts, overlap, bound, shell_inverse,
                                              coupled_iterations=48, shallow_band=retry_shell)
                    local_overlap = (contact_depth(scene, local, context.contacts)
                                     - context.contacts.physical_margin[None]).clamp_min(0.)
                    local_ok = ((local_overlap <= bound).all(-1) & physics.path_feasible(scene, path_reference, local)
                                & physics.valid_state(scene, local) & scene.geometry_oracle.motion(start, local)[0])
                    checks['shallow_contact_repair_accepted'] = local_ok
                    if bool(local_ok.all()):
                        trial, overlap, overlap_ok = local, local_overlap, local_ok
            if (repair_inverse_mass is not None and not bool(overlap_ok.all())
                    and bool(feasible.all())):
                from .inertial_motion_readout import separate_contacts
                projections = 2 if articulated_path is not None else 1
                if scene.metadata.get('coupled_surface_overlap_repair', False):
                    projections = 4
                dynamic_jaws = (articulated_path is not None and
                                scene.metadata.get('repair_articulated_contact', False))
                extra_projections = 4 if dynamic_jaws and projections == 4 else 0
                projection_approach = scene.metadata.get('contact_repair_approach_m', 5e-5)
                couple_shell_strain = (principal_limit is not None and
                                       scene.metadata.get('couple_shell_strain_repair', False))
                for sweep in range(projections + extra_projections):
                    trial = separate_contacts(scene,trial,context.contacts,overlap,bound,repair_inverse_mass,
                                              material_start=current if material_plan is not None else None)
                    if material_plan is not None:
                        trial, _, _, _ = bound_deformation(scene, current, trial, None, material_plan)
                    if dynamic_jaws:
                        trial, valid = physics.retract(scene,trial)
                        feasible = feasible & valid
                    if couple_shell_strain:
                        from .shell_contact_stability import limit_principal_stretch

                        # The contact correction may concentrate strain in
                        # one triangle. Restore material geometry and recheck
                        # all of the original contact witnesses before commit.
                        trial = limit_principal_stretch(
                            scene, start, trial, principal_limit, sweeps=2, motion_envelope=True)
                    overlap = (contact_depth(scene,trial,context.contacts)-context.contacts.physical_margin[None]).clamp_min(0.)
                    if bool((overlap<=bound).all()):break
                    if sweep + 1 == projections and extra_projections:
                        # Resolve near-threshold witnesses without relaxing
                        # the admission budget or repeatedly solving deep overlap.
                        if not bool((overlap-bound <= projection_approach).all()):break
                if dynamic_jaws:
                    repaired_gap = overlap
                    near = ((repaired_gap-bound).amax(-1) <= projection_approach) & (repaired_gap > bound).any(-1)
                    if context.contacts.rigid_count and bool(near.all()):
                        from .rigid_contact_repair import relieve_supported_overlap
                        trial = relieve_supported_overlap(scene,trial,context.contacts,repaired_gap,bound)
                        repaired_gap = (contact_depth(scene,trial,context.contacts) -
                                        context.contacts.physical_margin[None]).clamp_min(0.)
                    if (scene.metadata.get('cloth_only_overlap_projection', False) and
                            bool((repaired_gap > bound).any())):
                        # The finite articulated reaction is already in the
                        # accepted chart. Resolve the remaining cloth overlap
                        # with local material mobility to avoid moving a joint
                        # into a position that retraction immediately undoes.
                        cloth_inverse = repair_inverse_mass * (scene.kind == 1)[None, :, None, None]
                        local_trial, local_gap = trial, repaired_gap
                        if couple_shell_strain:
                            # Several jaw witnesses can share the same cloth
                            # vertex. Solve those shallow normals together
                            # before using individual residual projections.
                            for _ in range(2):
                                local_trial = separate_contacts(
                                    scene,local_trial,context.contacts,local_gap,bound,cloth_inverse,
                                    coupled_iterations=48,shallow_band=projection_approach)
                                local_gap = (contact_depth(scene,local_trial,context.contacts) -
                                             context.contacts.physical_margin[None]).clamp_min(0.)
                                if bool((local_gap <= bound).all()):
                                    break
                        for _ in range(12):
                            if bool((local_gap <= bound).all()):
                                break
                            local_trial = separate_contacts(scene,local_trial,context.contacts,local_gap,bound,
                                                            cloth_inverse,focus_worst=True)
                            local_gap = (contact_depth(scene,local_trial,context.contacts) -
                                         context.contacts.physical_margin[None]).clamp_min(0.)
                        if bool((local_gap <= bound).all()):
                            trial, repaired_gap = local_trial, local_gap
                    if extra_projections and bool(near.all()):
                        for _ in range(8):
                            if bool((repaired_gap<=bound).all()):break
                            trial = separate_contacts(scene,trial,context.contacts,repaired_gap,bound,
                                                      repair_inverse_mass,focus_worst=True)
                            if material_plan is not None:
                                trial, _, _, _ = bound_deformation(scene, current, trial, None, material_plan)
                            trial, valid = physics.retract(scene,trial)
                            feasible = feasible & valid
                            repaired_gap = (contact_depth(scene,trial,context.contacts) -
                                            context.contacts.physical_margin[None]).clamp_min(0.)
                    bulk_jaw_repair = scene.metadata.get('bulk_jaw_contact_repair', False)
                    if (material_plan is not None and (context.contacts.rigid_count or bulk_jaw_repair) and bool(near.all())
                            and not bool((repaired_gap <= bound).all())):
                        from .inertial_motion_readout import separate_material_patch
                        trial = separate_material_patch(scene, trial, context.contacts, bound, material_plan,
                                                        include_jaws=bulk_jaw_repair)
                        repaired_gap = (contact_depth(scene, trial, context.contacts) -
                                        context.contacts.physical_margin[None]).clamp_min(0.)
                else:
                    trial,valid = physics.retract(scene,trial)
                    feasible = feasible & valid
                    repaired_gap = (contact_depth(scene,trial,context.contacts)-context.contacts.physical_margin[None]).clamp_min(0.)
                overlap_ok = (repaired_gap <= bound).all(-1)
                feasible = (feasible & physics.path_feasible(scene,path_reference,trial)
                            & physics.valid_state(scene,trial) & scene.geometry_oracle.motion(start,trial)[0])
                repaired_excess, repaired_index = (repaired_gap - bound).max(-1)
                checks.update(repaired_contact_overlap=overlap_ok,repair_domain=feasible,
                              repaired_excess_overlap_m=repaired_excess.clamp_min(0),
                              repaired_worst_contact_owners=context.contacts.owners[repaired_index])
                if retry_shell is not None and len(start.x) == 1:
                    # Only rank near-feasible rays if all ordinary rays fail.
                    # The retained tensors belong to the specific immutable pose.
                    near_shell_trials.append((alpha, trial, repaired_gap, feasible, repaired_excess))
            if ((torch.cuda.is_current_stream_capturing() or _rsg.IN_SUPER_GRAPH) and rigid_repair_inverse_mass is not None and rigid_geometry is not None and alpha == 1.0):
                from .rigid_contact_repair import correct_overlap
                # Stage 1: branchless exact mirror of repair_near_bound (3 sweeps, max_travel=0.05*tol)
                _near_elig = ((overlap - bound) <= .05 * tolerance).all(-1)
                _sel = (overlap > bound - .05 * tolerance) if getattr(scene, 'rigid_tangent_readout', None) is not None else None
                _lt, _lg, _lo = trial, rigid_geometry, overlap
                for _ in range(3):
                    _ldone = (_lo <= bound).all(-1)
                    _nt = correct_overlap(scene, _lt, context.contacts, _lo, bound, rigid_repair_inverse_mass, maximum_travel=.05 * tolerance, skeleton=_lg[2], selected_rows=_sel)
                    _k3 = (~_ldone)[:, None, None]
                    _lt = State(torch.where(_k3, _nt.x, _lt.x), torch.where(_k3, _nt.q, _lt.q), _lt.v, _lt.omega)
                    _lg = context.contacts.geometry(scene, _lt)
                    _lo = (_lg[-1] - context.contacts.physical_margin[None]).clamp_min(0.)
                _use_near = (~overlap_ok) & feasible & _near_elig & (_lo <= bound).all(-1)
                _un3 = _use_near[:, None, None]
                trial = State(torch.where(_un3, _lt.x, trial.x), torch.where(_un3, _lt.q, trial.q), trial.v, trial.omega)
                overlap = torch.where(_use_near[:, None], _lo, overlap)
                overlap_ok = overlap_ok | _use_near
                # Stage 2: branchless exact mirror of 2-sweep general correct_overlap (max_travel=0.5*tol)
                _gt, _gg, _go = trial, rigid_geometry, overlap
                for _ in range(2):
                    _gdone = (_go <= bound).all(-1)
                    _nt = correct_overlap(scene, _gt, context.contacts, _go, bound, rigid_repair_inverse_mass, maximum_travel=.5 * tolerance, skeleton=_gg[2])
                    _k3 = (~_gdone)[:, None, None]
                    _gt = State(torch.where(_k3, _nt.x, _gt.x), torch.where(_k3, _nt.q, _gt.q), _gt.v, _gt.omega)
                    _gg = context.contacts.geometry(scene, _gt)
                    _go = (_gg[-1] - context.contacts.physical_margin[None]).clamp_min(0.)
                _use_gen = (~overlap_ok) & feasible & (_go <= bound).all(-1)
                _ug3 = _use_gen[:, None, None]
                trial = State(torch.where(_ug3, _gt.x, trial.x), torch.where(_ug3, _gt.q, trial.q), trial.v, trial.omega)
                overlap = torch.where(_use_gen[:, None], _go, overlap)
                overlap_ok = overlap_ok | _use_gen
                feasible = feasible & torch.where(_use_near | _use_gen, scene.geometry_oracle.motion(start, trial)[0], torch.ones_like(feasible))
            if (not (torch.cuda.is_current_stream_capturing() or _rsg.IN_SUPER_GRAPH) and rigid_repair_inverse_mass is not None and not bool(overlap_ok.all())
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
        if shell_box_guard:
            clear_of_sheet = box_sheet_gap(scene, trial) >= -allowance - 1e-7
            if ('repaired_contact_overlap' in checks and not torch.is_grad_enabled()
                    and bool(feasible.all()) and not bool(clear_of_sheet.all())):
                # A general overlap correction can move the sheet back into
                # the box. Resolve the finite sheet witnesses once more and
                # retain the same contact, material and motion bounds.
                corrected, valid = separate_box_from_sheet(
                    scene, trial, allowance, rigid_contacts=context.contacts.rigid)
                gap = box_sheet_gap(scene, corrected)
                overlap = (contact_depth(scene, corrected, context.contacts)
                           - context.contacts.physical_margin[None]).clamp_min(0.)
                clear = ((gap >= -allowance - 1e-7) & valid & (overlap <= bound).all(-1)
                         & physics.path_feasible(scene, path_reference, corrected)
                         & physics.valid_state(scene, corrected)
                         & scene.geometry_oracle.motion(start, corrected)[0])
                checks['box_sheet_clearance_repair'] = clear
                if bool(clear.all()):
                    box_lift = box_lift + ((corrected.x[:, shell_box_owner] - trial.x[:, shell_box_owner]) @ upward)
                    trial, clear_of_sheet = corrected, clear
            feasible = feasible & clear_of_sheet
            checks['box_sheet_clearance'] = clear_of_sheet
        finite = torch.stack([torch.isfinite(v).flatten(1).all(-1) for v in (trial.x, trial.q)]).all(0)
        if admit is not None and ((torch.cuda.is_current_stream_capturing() or _rsg.IN_SUPER_GRAPH) or bool((feasible & finite).all())):
            quality=admit(trial)
            feasible=feasible & quality
            if checks is not None:checks['steady_contact_quality']=quality
        if checks is not None:trial_checks.append({**checks, 'finite':finite})
        take = feasible & finite & ~selected
        selected = selected | take
        stop = False if (torch.cuda.is_current_stream_capturing() or _rsg.IN_SUPER_GRAPH) else (alpha and stop_after_acceptance and bool(selected.all()))
        if stop and len(start.x) == 1:
            # Keep the same pose tensors for terminal geometry and rates.
            chosen = State(trial.x, trial.q, start.v, start.omega)
        else:
            chosen = State(torch.where(take[:, None, None], trial.x, chosen.x),
                           torch.where(take[:, None, None], trial.q, chosen.q), start.v, start.omega)
        used = torch.where(take, used.new_full(used.shape, alpha), used)
        if shell_box_guard:
            accepted_lift = torch.where(take, box_lift, accepted_lift)
        if rigid_table_guard:
            accepted_table_lift = torch.where(take, table_lift, accepted_table_lift)
        if stop:
            if rigid_geometry is not None:
                # The single-batch direct path exits on its first accepted ray.
                context.rigid_accepted_geometry = chosen, rigid_geometry
            break
    if near_shell_trials and not bool(selected.any()):
        from .inertial_motion_readout import separate_contacts

        scores = torch.cat([excess.masked_fill(~domain | ~torch.isfinite(excess), torch.inf)
                            for _, _, _, domain, excess in near_shell_trials]).tolist()
        best = min(range(len(scores)), key=scores.__getitem__)
        if scores[best] <= retry_shell:
            retry_alpha, trial, repaired_gap, _, _ = near_shell_trials[best]
            inverse = repair_inverse_mass * (scene.kind == 1)[None, :, None, None]
            for sweep in range(24):
                near_bound = bool(((repaired_gap - bound) <= 5e-5).all())
                trial = separate_contacts(scene, trial, context.contacts, repaired_gap, bound, inverse,
                                          focus_worst=sweep >= 4, coupled_iterations=48,
                                          target_clearance=1e-7 if sweep >= 4 and near_bound else None)
                repaired_gap = (contact_depth(scene, trial, context.contacts) -
                                context.contacts.physical_margin[None]).clamp_min(0.)
                if bool((repaired_gap <= bound).all()):
                    break
            drive_packet = getattr(context, 'shell_drive_packet', None)
            if drive_packet is not None and not bool((repaired_gap <= bound).all()):
                from .joint_drive_readout import separate_shell_and_drives

                plan = drive_packet['plan']
                axes = scene.joint_coordinates(trial, context.previous_angle, jacobian=False).axis
                chart = axes[:, plan['rows'], plan['slot']]
                clearance = min(5e-6, .01 * retry_shell)
                if scene.metadata.get('coupled_shell_contact_load', False):
                    # Aim inside the same bound so a residual from the
                    # rotation of the jaw plane does not reject the ray.
                    clearance = min(25e-6, .05 * retry_shell)
                for _ in range(2):
                    local, corrected_chart = separate_shell_and_drives(
                        scene, trial, context.contacts, repaired_gap - bound, chart, drive_packet,
                        articulated_path[3], context.dt, retry_shell,
                        target_clearance=clearance)
                    if local is trial:
                        break
                    local, valid = physics.retract(scene, local)
                    local_gap = (contact_depth(scene, local, context.contacts)
                                 - context.contacts.physical_margin[None]).clamp_min(0.)
                    if not bool((valid & ((local_gap - bound).amax(-1) <
                                         (repaired_gap - bound).amax(-1))).all()):
                        break
                    trial, repaired_gap, chart = local, local_gap, corrected_chart
                    if bool((repaired_gap <= bound).all()):
                        break
            selected = ((repaired_gap <= bound).all(-1) & physics.path_feasible(scene, path_reference, trial)
                        & physics.valid_state(scene, trial) & scene.geometry_oracle.motion(start, trial)[0])
            if admit is not None and bool(selected.all()):
                selected = selected & admit(trial)
            if bool(selected.all()):
                chosen = trial
                used = used.new_full(used.shape, retry_alpha)
            trial_checks[-1].update(shell_overlap_retry_accepted=selected, shell_overlap_retry_alpha=retry_alpha,
                                    shell_overlap_retry_excess_m=(repaired_gap - bound).amax(-1).clamp_min(0))
    fresh_jaw_limit = scene.metadata.get('fresh_material_jaw_guard_m')
    training_projection = torch.is_grad_enabled() and scene.metadata.get('differentiate_shell_contact_projection', False)
    if ((scene.metadata.get('project_shell_contact_transport', False)
             or scene.metadata.get('balance_shell_jaw_pressure_m') is not None)
            and not scene.metadata.get('predict_shell_grasp_transport', False)
            and (training_projection or not torch.is_grad_enabled())
            and trial_checks is not None
            and old_overlap is not None and old_overlap.numel() and bool(selected.all())):
        corrected, checked = _accepted_shell_transport(
            scene, physics, context, path_reference, start, chosen, selected, bound, repair_inverse_mass)
        if corrected is not chosen:
            if (scene.metadata.get('balance_shell_jaw_pressure_m') is not None and admit is not None
                    and bool(checked.all())):
                checked = checked & admit(corrected)
            trial_checks[-1]['shell_transport_friction_accepted'] = checked
            if bool(checked.all()):
                if training_projection:
                    corrected = State(corrected.x.detach() + (chosen.x - chosen.x.detach()),
                                      corrected.q.detach() + (chosen.q - chosen.q.detach()),
                                      chosen.v, chosen.omega, chosen.history)
                chosen = corrected
    if (fresh_jaw_limit is not None and context is not None and trial_checks is not None
            and material_plan is not None and not torch.is_grad_enabled()
            and len(start.x) == 1 and bool(selected.all())):
        from .material_momentum_readout import couple_jaw_volume_repair, refresh_jaw_overlap

        if scene.metadata.get('coupled_jaw_volume_projection', False):
            corrected = couple_jaw_volume_repair(
                scene, path_reference, chosen, context.contacts, fresh_jaw_limit, material_plan)
        else:
            corrected = refresh_jaw_overlap(scene, path_reference, chosen, context.contacts, fresh_jaw_limit)
            if corrected is not chosen:
                corrected, _, _, _ = bound_deformation(scene, path_reference, corrected, None, material_plan)
        if corrected is not chosen:
            gap = (contact_depth(scene, corrected, context.contacts) - context.contacts.physical_margin[None]).clamp_min(0.)
            checked = ((gap <= bound).all(-1) & physics.path_feasible(scene, path_reference, corrected)
                       & physics.valid_state(scene, corrected) & scene.geometry_oracle.motion(start, corrected)[0])
            if bool(checked.all()):
                chosen = corrected
                trial_checks[-1]['fresh_jaw_overlap_repair'] = checked
    if context is not None:
        context.direct_geometric_trials = trials
        if not has_advanced_seed:
            context.direct_advance_scale = used * cap
            context.direct_trial_checks = trial_checks
        if shell_box_guard:
            context.pinned_shell_box_lift = accepted_lift
        if rigid_table_guard:
            context.rigid_table_lift = accepted_table_lift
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
