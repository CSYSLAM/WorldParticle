"""Fixed-budget shared primal/dual rigid-contact step, without VBD calls."""
import torch
from . import math3d as so3
from .data import State
from .mixed_physics import predictor,mass_whitening
from .protected_response import protected_update
from .rigid_contact_system import begin,rows,system,coarse,relation_features,merit
from .unified_graph import build_topology

INERTIAL_CONTRACTS = frozenset((
    'rigid_contact_primal_dual_v21', 'rigid_joint_contact_finite_v26',
    'elastic_shape_contact_v33', 'elastic_surface_joint_contact_v38',
    'elastic_surface_joint_self_contact_v58', 'rod_shape_contact_com_v40',
    'rod_finite_joint_contact_com_v143', 'elastic_rod_surface_joint_self_contact_v222',
))


def move(scene,state,update,alpha):
    function=_move_tensor
    if (getattr(scene,'compiled_candidate_kernels',False)
            and not torch.is_grad_enabled() and state.x.is_cuda):
        from .compiled_contact import evaluate as compiled
        function=lambda *args:compiled(_move_tensor,*args)
    x,q=function(state.x,state.q,update,alpha,scene.dof)
    return State(x,q,state.v,state.omega)


def _move_tensor(x,q,update,alpha,dof):
    delta=update*alpha[...,None]*dof
    return x+delta[...,:3],so3.normalize(so3.multiply(so3.exp(delta[...,3:]),q))


def angular_travel(current, candidate):
    return so3.log(so3.multiply(candidate.q, so3.conjugate(current.q))).norm(dim=-1)


def acceptance_groups(scene,c,depth,travel,*,labels=False):
    # Only a real body pair reachable within this proposed motion shares an
    # acceptance decision. Static world never unites independent bodies.
    possible=(depth[0]+travel[0,c.owners].sum(-1)>=0)&(c.material>0)
    graph=build_topology(scene.kind,scene.movable,scene.object_id,c.owners,torch.full((len(c.owners),),7,device=scene.device,dtype=torch.long),potential_active=possible)
    if labels:return graph.interaction_id
    return [torch.where(graph.interaction_id==i)[0] for i in torch.unique(graph.interaction_id).tolist() if bool(scene.movable[graph.interaction_id==i].any())]


def choose(scene,current,start,update,tx,tq,context,frozen,alphas,*,physics=None,acceptance_labels=None,prepared_geometric=None,geometry_prepared=False,remaining_motion_scale=False,global_merit=False):
    c=context.contacts;oracle=scene.geometry_oracle
    energy=merit if physics is None else physics.merit
    grouping=acceptance_groups if physics is None else physics.acceptance_groups
    def evaluate(candidate):
        return energy(scene,candidate,start,tx,tq,context,frozen)
    use_prepared_merit = (not torch.is_grad_enabled() and scene.metadata.get('prepare_line_search_merit',False)
                          and not getattr(scene,'compiled_candidate_kernels',False)
                          and hasattr(physics,'prepare_line_search_merit'))
    with torch.no_grad():
        if use_prepared_merit:
            evaluate=physics.prepare_line_search_merit(scene,start,tx,tq,context,frozen)
        from .soft_cloth_graphs import make_merit_graph_fn
        if not scene.metadata.get('surface_tangent_history_capacity',0):
            evaluate=make_merit_graph_fn(evaluate)
        before=evaluate(current)
    full=move(scene,current,update,torch.ones_like(current.x[...,0]))
    _,travel=oracle.motion(current,full)
    fast=global_merit or bool(getattr(scene,'fast_rigid_contact',False))
    recover_crossing = (global_merit and scene.metadata.get('residual_crossing_transport_recovery', False)
                        and hasattr(physics, 'recover_crossing_transport'))
    recover_shell = (recover_crossing and scene.metadata.get('residual_coupled_shell_recovery', False)
                     and hasattr(physics, 'recover_coupled_shell_domain'))
    self_snapshot = getattr(c, 'self_snapshot', None)
    trace_admission = (global_merit and self_snapshot is not None and hasattr(physics, 'path_feasible')
                       and scene.metadata.get('trace_residual_self_admission'))
    ray_admission = [] if trace_admission else None
    group_options={}
    if 'topology_active' in frozen:group_options['metric_active']=frozen['topology_active']
    if global_merit:
        groups = torch.zeros(scene.n, dtype=torch.long, device=scene.device)
    elif acceptance_labels is None:
        groups=grouping(scene,c,frozen['raw_depth'],travel,labels=fast,**group_options)
    else:
        groups=acceptance_labels if fast else [torch.where(acceptance_labels==label)[0]
            for label in torch.unique(acceptance_labels[scene.movable]).tolist()]
    if global_merit:old_group=before.sum(-1,keepdim=True)
    elif fast:old_group=before.new_zeros(before.shape).index_add(1,groups,before)
    elif use_prepared_merit:old_groups=tuple(before[:, ids].sum(-1) for ids in groups)
    selected=torch.zeros_like(current.x[...,0],dtype=torch.bool);chosen=current
    # Surface/joint merit, retraction and path checks have no persistent
    # side effects. Repair supervision is different: it records every trial,
    # so retain its full schedule even after the selected states are final.
    completed_surface_search=(scene.metadata.get('contract')=='elastic_surface_joint_contact_v38'
        and not (getattr(scene,'learned_contact_repair',False) and hasattr(c,'self_snapshot'))
        and not scene.metadata.get('evaluate_all_line_search_rays',False))
    completed_self_search=(scene.metadata.get('skip_consumed_self_contact_rays',False)
        and hasattr(c,'self_snapshot') and not torch.is_grad_enabled()
        and not scene.metadata.get('evaluate_all_line_search_rays',False))
    used=torch.zeros_like(current.x[...,0])
    if global_merit:
        selected_ray = used.new_zeros(len(used))
    winding = getattr(context, 'residual_winding_travel', None)
    if winding is not None:
        spec = scene.joint_spec
        single = spec.angular_mode == 1
        affected = spec.owners[single]
        reserve = .2 * scene.movable if getattr(scene, 'mimic_spec', None) is not None else 0.
    scaled=prepared_geometric
    if not geometry_prepared and physics is not None and hasattr(physics,'proposal_scale'):
        scaled=physics.proposal_scale(scene,current,update)
    if scaled is not None:
        cap,cap_valid,detail=scaled
        context.geometric_step_caps=getattr(context,'geometric_step_caps',[])+[detail]
        context.geometric_step_valid=getattr(context,'geometric_step_valid',torch.ones_like(cap_valid))&cap_valid
    if remaining_motion_scale:
        from .contact_motion_step import proposal_scale
        effective=update if scaled is None or geometry_prepared else update*scaled[0][...,None]
        motion_cap,motion_cap_valid,motion_detail=proposal_scale(
            scene,start,current,effective,differentiable=global_merit)
        context.motion_step_caps=getattr(context,'motion_step_caps',[])+[motion_detail]
        context.motion_step_valid=getattr(context,'motion_step_valid',torch.ones_like(motion_cap_valid))&motion_cap_valid
    volume_projection = None
    volume_path_plan = None
    restore_volume_margin = False
    if global_merit and getattr(scene, 'project_residual_tet_compression', False):
        from .volumetric_response import material_groups, preserve_free_material_centers, project_element_volume
        plan = material_groups(scene)
        nodes, material_group_ids, weights, free, mobile, length, _, elements = plan
        volume_projection = nodes, material_group_ids, weights, free, mobile, length, elements, current.x[:, nodes]
        clearance = min(scene.tet_floor + 2e-5, 1.)
        if scene.metadata.get('residual_tet_volume_path_limiter', False) and bool(free.any()):
            volume_path_plan = plan
            if scene.metadata.get('residual_tet_volume_margin_recovery', False):
                from .feasibility import tetrahedron_prefix_minimum

                minimum = tetrahedron_prefix_minimum(scene, current.x, current.x, current.x.new_ones(len(current.x)))
                restore_volume_margin = bool((minimum < clearance).any())
    rays = [(alpha, False, False) for alpha in alphas]
    if volume_path_plan is not None:
        rays.append((alphas[0], True, False))
    if restore_volume_margin:
        # A feasible iterate can be too close to the floor to survive native
        # roundoff. Retract only the affected elements and test the same path
        # and merit as for an unmodified learned trial.
        scales = dict.fromkeys((alphas[0], alphas[len(alphas) // 2], alphas[-1]))
        rays.extend((alpha, True, True) for alpha in scales)
    for alpha, limit_volume_path, restore_margin in rays:
        trial_scale=torch.full_like(used,alpha)
        if scaled is not None and not geometry_prepared:trial_scale=trial_scale*cap
        if remaining_motion_scale:trial_scale=trial_scale*motion_cap[:,None]
        candidate=move(scene,current,update,trial_scale)
        if volume_projection is not None:
            nodes, material_group_ids, weights, free, mobile, length, elements, before = volume_projection
            proposed = candidate.x[:, nodes]
            positions = project_element_volume(scene, before, proposed, nodes, elements, mobile, length,
                                               clearance, restore_margin=restore_margin)
            positions = preserve_free_material_centers(proposed, positions, material_group_ids, weights, free)
            candidate = State(candidate.x.index_copy(1, nodes, positions), candidate.q,
                              candidate.v, candidate.omega, candidate.history)
        if getattr(scene,'learned_contact_repair',False):
            from .self_contact_repair import candidate as repair_candidate
            candidate=repair_candidate(scene,candidate,context)
        feasible=torch.ones(len(candidate.x),device=candidate.x.device,dtype=torch.bool)
        if winding is not None:
            with torch.no_grad():
                predicted_travel = winding + angular_travel(current, candidate) + reserve
                chart = (predicted_travel[:, affected].sum(-1) < torch.pi - 1e-6).all(-1)
        if physics is not None:candidate,feasible=physics.retract(scene,candidate)
        if limit_volume_path:
            from .volumetric_response import limit_free_volume_path

            candidate = limit_free_volume_path(scene, current, candidate, volume_path_plan)
        if winding is not None:
            with torch.no_grad():
                actual_travel = winding + angular_travel(current, candidate)
                feasible = feasible & chart & (actual_travel[:, affected].sum(-1) < torch.pi - 1e-6).all(-1)
        if physics is not None and hasattr(physics,'path_feasible'):
            path_valid = physics.path_feasible(scene, current, candidate)
            if ray_admission is not None:
                blocked = getattr(self_snapshot, 'blocked_path_owners', None)
                ray = {'alpha': alpha, 'retraction_valid': feasible.detach(),
                       'material_path_valid': getattr(self_snapshot, 'material_path_valid', None),
                       'material_endpoint_valid': getattr(self_snapshot, 'material_endpoint_valid', None),
                       'original_path_valid': path_valid.detach(),
                       'blocked_contact_rows': None if blocked is None else [len(rows) for rows in blocked],
                       **getattr(self_snapshot, 'endpoint_self_checks', {})}
                ray_admission.append(ray)
            if recover_shell and (alpha in (1., .0625) or alpha == alphas[-1]) and bool(feasible.all() and not path_valid.all()):
                repaired = physics.recover_coupled_shell_domain(scene, start, current, candidate, evaluate, old_group)
                if repaired is not None:
                    candidate = repaired
                    path_valid = torch.ones_like(path_valid)
                    context.residual_coupled_shell_recoveries = getattr(context, 'residual_coupled_shell_recoveries', 0) + 1
            if recover_crossing and bool(feasible.all() and not path_valid.all()):
                recovered = physics.recover_crossing_transport(scene, start, current, candidate, evaluate, old_group)
                if recovered is not None:
                    candidate, repaired_path = recovered
                    path_valid = torch.ones_like(path_valid)
                    if repaired_path:
                        context.residual_path_recoveries = getattr(context, 'residual_path_recoveries', 0) + 1
                    else:
                        context.residual_crossing_recoveries = getattr(context, 'residual_crossing_recoveries', 0) + 1
            feasible=feasible&path_valid
        motion_ok,_=oracle.motion(start,candidate)
        motion_ok=motion_ok&feasible
        if scaled is not None:motion_ok=motion_ok&cap_valid
        if remaining_motion_scale:motion_ok=motion_ok&motion_cap_valid
        if ray_admission is not None:
            ray['accepted_path_after_recovery'] = path_valid.detach()
            ray['motion_and_caps_valid'] = motion_ok.detach()
        # A global ray with no feasible state cannot be selected. Leave the
        # material and contact merit evaluation to trials that can commit.
        if global_merit and not torch.is_grad_enabled() and not bool(motion_ok.any()):
            continue
        with torch.no_grad():value=evaluate(candidate)
        if fast:
            new_group=value.sum(-1,keepdim=True) if global_merit else value.new_zeros(value.shape).index_add(1,groups,value)
            ceiling=old_group if global_merit else old_group+1e-12+old_group.abs()*1e-7
            if ray_admission is not None:
                ray['merit_change'] = (new_group - ceiling).detach()
            good=(new_group<=ceiling)&motion_ok[:,None]&torch.isfinite(new_group)
            if scaled is not None or remaining_motion_scale:
                changed=((candidate.x!=current.x).any(-1)|(candidate.q!=current.q).any(-1))&scene.movable[None]
                changed_groups=torch.zeros_like(changed,dtype=torch.long).index_add(1,groups,changed.long())
                good=good&(changed_groups>0)
            take=good[:,groups]&~selected&scene.movable[None]
        else:
            take=torch.zeros_like(selected)
            for index,ids in enumerate(groups):
                old=old_groups[index] if use_prepared_merit else before[:,ids].sum(-1)
                new=value[:,ids].sum(-1)
                good=(new<=old+1e-12+old.abs()*1e-7)&motion_ok&torch.isfinite(new)
                if scaled is not None or remaining_motion_scale:
                    changed=(candidate.x[:,ids]!=current.x[:,ids]).any(-1)|(candidate.q[:,ids]!=current.q[:,ids]).any(-1)
                    good=good&changed.any(-1)
                take[:,ids]=good[:,None]&~selected[:,ids]
        chosen=State(torch.where(take[...,None],candidate.x,chosen.x),torch.where(take[...,None],candidate.q,chosen.q),start.v,start.omega)
        feedback_scale=alpha if scaled is None else (alpha*cap if geometry_prepared else trial_scale)
        if remaining_motion_scale:
            feedback_scale=alpha*motion_cap[:,None] if scaled is None else (alpha*cap*motion_cap[:,None] if geometry_prepared else trial_scale)
        if global_merit:
            selected_ray = torch.where(take.any(-1), alpha, selected_ray)
            if limit_volume_path:
                context.residual_tet_volume_path_recoveries = (
                    getattr(context, 'residual_tet_volume_path_recoveries', 0) + int(take.any()))
            if restore_margin:
                context.residual_tet_volume_margin_recoveries = (
                    getattr(context, 'residual_tet_volume_margin_recoveries', 0) + int(take.any()))
        selected|=take;used=torch.where(take,feedback_scale,used)
        # This contract's retraction, energy and path queries are pure. Once
        # every movable group has accepted a ray, later rays cannot replace
        # any chosen state or feedback. Keep their full budget for groups
        # which still need a smaller admissible step.
        if (scene.metadata.get('contract')=='elastic_rod_surface_joint_self_contact_v222'
                or completed_surface_search or completed_self_search or global_merit) and bool((selected|~scene.movable[None]).all()):
            break
    if ray_admission is not None:
        context.residual_ray_admission = getattr(context, 'residual_ray_admission', []) + [ray_admission]
    selected=selected|~scene.movable[None]
    if winding is not None:
        with torch.no_grad():
            context.residual_winding_travel = winding + angular_travel(current, chosen)
    if global_merit:
        context.selected_line_search_ray = selected_ray
    return chosen,selected,used


def step(model,scene,start,dt,learned,force,torque,*,physics=None):
    if len(start.x)!=1 or physics is None and start.history is not None:raise ValueError('Initial rigid-contact contract requires batch1 and no cross-step contact warm start')
    begin_rows=begin if physics is None else physics.begin
    evaluate_rows=rows if physics is None else physics.rows
    evaluate_system=system if physics is None else physics.system
    make_coarse=coarse if physics is None else physics.coarse
    encode_relations=relation_features if physics is None else physics.relation_features
    optimizer = getattr(model, 'residual_optimizer', None)
    residual_iterations = optimizer is not None
    optimizer_inference = residual_iterations and not torch.is_grad_enabled()
    optimizer_features = None
    fixed_friction = residual_iterations and model.config.get('residual_fixed_friction_potential', False)
    trace_residual_branches = residual_iterations and scene.metadata.get('trace_residual_branches', False)
    residual_branches = [] if trace_residual_branches else None
    differentiable_ray = residual_iterations and model.config.get('residual_differentiable_metric_ray', False)
    alphas = model.config.get('line_search', [1., .5, .25, .125, .0625])
    inertial=model.config.get('direct_inertial_prediction',False)
    scene.inertial_response_features=inertial
    scene.inertial_coupled_readout=inertial and model.config.get('inertial_coupled_readout',False)
    scene.inertial_volume_support=(scene.inertial_coupled_readout and model.config.get('inertial_volume_support',False)
        and scene.metadata.get('contract')=='elastic_surface_joint_contact_v38' and len(scene.tets)>0)
    scene.inertial_support_angular_balance=(scene.inertial_volume_support
        and model.config.get('inertial_support_angular_balance',False))
    if not hasattr(scene,'geometry_oracle') or not hasattr(scene,'candidates'):raise ValueError('Fresh collision snapshot and motion envelope are required')
    scene.use_exact_inertia=True
    scene.component_batch=bool(model.config.get('rigid_component_batch',False))
    scene.fast_rigid_contact=bool(model.config.get('rigid_contact_singleton_fast_path',False)) if physics is None else bool(model.config.get('general_joint_singleton_fast_path',False))
    scene.fast_rigid_contact=scene.fast_rigid_contact or scene.component_batch
    if physics is not None and not getattr(physics,'supports_rigid_component_batch',True):
        scene.component_batch=bool(model.config.get('mixed_component_batch',False));scene.fast_rigid_contact=scene.component_batch
    if physics is not None and not getattr(physics,'supports_component_batch',True):
        scene.component_batch=False;scene.fast_rigid_contact=False
    scene.metadata['learned_elastic_shape_response']=bool(
        learned and getattr(model,'elastic_shape_head',None) is not None)
    if model.config.get('analytic_elastic_response',False):scene.metadata['elastic_shape_response']=True
    tx,tq=predictor(scene,start,dt,force,torque)
    oracle=scene.geometry_oracle;forecast=State(tx,tq,start.v,start.omega)
    predictor_motion_valid,forecast_travel=oracle.motion(start,forecast)
    predictor_physics_valid=torch.ones_like(predictor_motion_valid)
    bounded_target=bool(scene.metadata.get('bounded_motion_forecast_target_only',False) or
                        residual_iterations and model.config.get('contact_motion_ray_step',False))
    if bounded_target and ((physics is None and not residual_iterations) or not model.config.get('contact_motion_ray_step',False)):
        raise ValueError('A target-only forecast requires physics and a bounded motion ray on every proposal')
    # A free-flight target may cross the query envelope while its constrained
    # physical solution stays inside it. Every actual proposal still passes
    # the remaining-motion cap, retraction/path checks and the native oracle.
    valid=(torch.isfinite(tx).all((1,2))&torch.isfinite(tq).all((1,2))) if bounded_target else predictor_motion_valid
    repair_enabled=bool(getattr(scene,'learned_contact_repair',False)) and hasattr(scene.candidates,'self_snapshot')
    if physics is not None and not repair_enabled:
        predictor_physics_valid=physics.predictor_domain(scene,start,forecast,model.config,dt=dt)
        valid=valid&predictor_physics_valid
    compact_direct_rows=(physics is None and inertial and learned and model.direct_response is not None
                         and model.config.get('unroll',4)==1 and not torch.is_grad_enabled()
                         and scene.metadata.get('compact_rigid_direct_rows',False))
    compact_surface_terminal=(inertial and learned and model.direct_response is not None
                              and model.config.get('unroll',4)==1 and not torch.is_grad_enabled()
                              and scene.metadata.get('contract') in ('elastic_surface_joint_contact_v38',
                                                                     'elastic_surface_joint_self_contact_v58')
                              and getattr(scene,'fast_inference_assembly',False)
                              and scene.metadata.get('compact_surface_terminal_rows',False)
                              and not getattr(scene,'request_physical_load_packets',False)
                              and not getattr(scene,'request_contact_wrench',False))
    candidates = scene.candidates
    if residual_iterations and torch.is_grad_enabled() and model.config.get('residual_primitive_gradients', False):
        from .rigid_witness_gradient import attach
        candidates = attach(scene, start, candidates)
    surface_planes = bool(model.config.get('residual_surface_plane_gradients', False))
    surface_boxes = bool(model.config.get('residual_surface_box_gradients', False))
    if residual_iterations and torch.is_grad_enabled() and (surface_planes or surface_boxes):
        from .rigid_witness_gradient import attach_surface_primitives
        candidates = attach_surface_primitives(scene, start, candidates, planes=surface_planes, boxes=surface_boxes)
    plane_temperature = model.config.get('residual_plane_witness_temperature_m')
    if plane_temperature is not None:
        from .rigid_witness_gradient import regularize_infinite_plane_features
        candidates = regularize_infinite_plane_features(scene, start, candidates, plane_temperature)
    box_temperature = model.config.get('residual_box_witness_temperature_m')
    if residual_iterations and box_temperature is not None:
        from .rigid_witness_gradient import regularize_box_faces
        candidates = regularize_box_faces(scene, start, candidates, box_temperature)
    if compact_direct_rows:
        context=begin_rows(scene,start,scene.candidates,dt,reuse_direct_geometry=True)
    else:
        context=begin_rows(scene,start,candidates,dt)
    context.differentiate_surface_friction_history = residual_iterations and torch.is_grad_enabled()
    if residual_iterations and model.config.get('residual_exact_winding_certification', False) and hasattr(scene, 'joint_spec'):
        from .general_joint_system import prescribed_winding_motion
        context.residual_winding_travel = prescribed_winding_motion(scene, start, dt)[0].detach()
    if (physics is not None and physics.__name__.endswith('surface_joint_system')
            and scene.metadata.get('surface_tangent_memory',False)):
        from .surface_tangent_memory import seed_learned
        seed_learned(model,scene,start,context,learned)
    current=start;feedback=torch.ones_like(start.x[...,0]);roots=torch.zeros_like(feedback,dtype=torch.bool)
    if repair_enabled:
        from .self_contact_repair import candidate as repair_candidate
        from .mixed_contact_system import path_feasible as material_path
        snapshot=scene.candidates.self_snapshot;n=len(snapshot.reference)
        reference=State(torch.cat((snapshot.reference[None],start.x[:,n:]),1),start.q,start.v,start.omega,start.history)
        current=repair_candidate(scene,current,context)
        predictor_physics_valid=physics.predictor_domain(scene,current,forecast,model.config,dt=dt)&material_path(scene,reference,current)
        # Free-flight is an inertial target. Only accepted/repaired geometry
        # spends the query envelope; a distant target is not itself a step.
        valid=torch.isfinite(tx).all((1,2))&torch.isfinite(tq).all((1,2))&predictor_physics_valid
    warm_diagnostic=None
    boundary_carrier_accepted = False
    predictor_rejection = None
    if repair_enabled and hasattr(physics, 'predictor_domain_checks') and not torch.is_grad_enabled():
        if not bool(predictor_physics_valid.all()):
            predictor_rejection = physics.predictor_domain_checks(scene, current, forecast, model.config, dt=dt)
            predictor_rejection['path_from_accepted_reference'] = material_path(scene, reference, current)
    if inertial:
        from .linearization_mode import first_order_rows
        contact_port_active=(getattr(scene,'inertial_steady_admission',None) is not None
                             or model.config.get('inertial_contact_port_all_phases',False))
        anchor=current
        # Read features inside the current collision envelope. A distant
        # inertial target still contributes its first-order forcing.
        in_range=predictor_motion_valid[:,None,None]
        current=State(torch.where(in_range,tx,anchor.x),torch.where(in_range,tq,anchor.q),start.v,start.omega)
        joint_head=getattr(model.direct_response,'joint_drive',None)
        joint_packet=None
        joint_carrier=None
        if joint_head is not None:
            from . import joint_drive_readout as drive
            joint_packet=drive.prepare(scene,start,dt)
            if joint_packet is not None:
                if scene.metadata.get('zero_unloaded_drive_bias', False):
                    joint_packet['unloaded'] = ~drive.contact_loaded_drives(
                        scene, start, context.contacts, joint_packet['plan'])
                prior,_,_=joint_head(joint_packet,None,dt)
                tets = getattr(scene, 'tets', None)
                volumetric_carrier = (getattr(model.direct_response, 'volumetric', None) is not None
                                      and tets is not None and tets.numel() > 0)
                if (contact_port_active or volumetric_carrier
                        or scene.metadata.get('inertial_incremental_joint_carrier', False)
                        or getattr(scene, 'capture_incremental_joint_carrier', False)):
                    fitted=drive.apply(joint_packet['plan'],joint_packet['position'],start)
                    joint_carrier=(fitted,start)
                    joint_packet['incremental_carrier']=True
                current=drive.apply(joint_packet['plan'],prior,current,carrier=joint_carrier)
        with torch.no_grad(),first_order_rows():
            updated=evaluate_rows(scene,current,start,context)
        if joint_packet is not None:updated['direct_drive_packet']=joint_packet
    else:
        frozen=evaluate_rows(scene,current,start,context)
        warm=torch.cat((tx-current.x,so3.log(so3.multiply(tq,so3.conjugate(current.q)))),-1)
        if scene.metadata.get('contact_aware_warm_start',model.config.get('contact_aware_warm_start',False)):
            from .contact_warm_start import prepare
            warm,warm_diagnostic=prepare(scene,current,warm,context,frozen)
        bounded_warm = bool(model.config.get('contact_motion_ray_step',False))
        if residual_iterations and scene.metadata.get('residual_shell_boundary_carrier',False):
            from .shell_contact_stability import follow_boundary_carrier

            warm_forecast = move(scene,current,warm,feedback)
            carried = follow_boundary_carrier(scene,start,warm_forecast)
            correction = carried.x - warm_forecast.x
            if bool((correction != 0.).any()):
                proposal = torch.cat((warm[..., :3] + correction, warm[..., 3:]), -1)
                candidate, carrier_selected, _ = choose(scene,current,start,proposal,tx,tq,context,frozen,alphas[:3],
                    physics=physics,remaining_motion_scale=bounded_warm,global_merit=True)
                boundary_carrier_accepted = bool((carrier_selected & scene.movable[None]).any())
                if boundary_carrier_accepted:
                    current,warm_selected = candidate,carrier_selected
        if not boundary_carrier_accepted:
            current,warm_selected,_=choose(scene,current,start,warm,tx,tq,context,frozen,alphas,physics=physics,
                remaining_motion_scale=bounded_warm,global_merit=residual_iterations)
        del frozen
    minimum=torch.ones(len(start.x),device=scene.device,dtype=start.x.dtype)
    dual_only=torch.zeros_like(roots);last_physical=start.x.new_zeros(*start.x.shape[:2],6)
    rod_retention=scene.metadata.get('contract') in ('rod_shape_contact_com_v40','rod_finite_joint_contact_com_v143','elastic_rod_surface_joint_self_contact_v222') and bool(model.config.get('rod_retain_accepted_primal_iterate',False))
    self_retention=scene.metadata.get('contract') in ('elastic_surface_joint_self_contact_v58','elastic_rod_surface_joint_self_contact_v222') and bool(model.config.get('self_retain_accepted_primal_iterate',False))
    allow_stall=(scene.metadata.get('contract') in ('elastic_shape_contact_v33','elastic_surface_joint_contact_v38','elastic_surface_joint_dynamic_proxy_v300') and bool(model.config.get('allow_internal_stall',False))) or rod_retention or self_retention
    retain_accepted=(allow_stall and bool(model.config.get('retain_accepted_primal_iterate',False))) or rod_retention or self_retention
    if residual_iterations:
        allow_stall = retain_accepted = True
    progressed=torch.zeros_like(roots) if retain_accepted else None
    if repair_enabled and retain_accepted:progressed[:]=True
    if residual_iterations:
        progressed = warm_selected & ((current.x != start.x).any(-1) |
                                      (current.q != start.q).any(-1)).any(-1, keepdim=True)
        previous_residual = start.x.new_zeros(*start.x.shape[:2], 6)
        accepted_displacement = torch.zeros_like(previous_residual)
        merit_function = merit if physics is None else physics.merit
        merit_changes = []
        residual_ray_choices = []
        metric_proposal_scales = []
        residual_sizes = []
    w=mass_whitening(scene,start,dt).detach();eye=torch.eye(6,device=scene.device,dtype=start.x.dtype)
    iterations=[];metric_ray_scales=[];activation_ray_scales=[];separate_ray_scales=[]
    plane_mask=None
    bulk_readout_applied=False
    volumetric_shape_scale=None
    passive_chart = getattr(scene, 'passive_support_chart', None)
    coupled_chart = getattr(scene, 'coupled_stack_chart', None)
    if scene.inertial_coupled_readout and scene.metadata.get('causal_stack_support', False):
        from .coupled_stack_support import causal_stack_chart
        coupled_chart = causal_stack_chart(scene, start, context.contacts)
    bulk_head=getattr(scene,'material_momentum_readout',None)
    use_bulk=False
    finer_readout = None
    if scene.inertial_coupled_readout and bulk_head is not None:
        from .material_momentum_readout import DT,attach
        readout_dt = scene.metadata.get('material_readout_dt', DT)
        finer = getattr(scene, 'finer_material_readout', None)
        if finer is not None and dt <= finer[2] + 1e-10:
            finer_readout = finer
            readout_dt = finer[2]
        use_bulk=(abs(dt-readout_dt)<1e-10 or
                  (scene.metadata.get('fractional_material_readout', False) and 0. < dt < readout_dt))
    material_plan = None
    mesh_bulk = bulk_head is not None and 'pad_offset' not in scene.material_momentum_geometry
    shared_volume = not use_bulk and getattr(model.direct_response, 'volumetric', None) is not None
    protect_bulk_shape = use_bulk and 'learned_volume_floor' in scene.metadata
    if scene.inertial_coupled_readout and (mesh_bulk or shared_volume or protect_bulk_shape):
        from .volumetric_response import bound_deformation, material_groups
        material_plan = material_groups(scene)
    replaces_port_material=(coupled_chart is not None or
                            use_bulk and getattr(scene,'material_strain_readout',None) is not None)
    omit_material_seed=replaces_port_material and scene.metadata.get('omit_analytic_strain_seed',False)
    skip_legacy_support=(replaces_port_material and scene.inertial_volume_support
                         and scene.metadata.get('learned_material_support',False))
    predictor_rounds=0 if inertial else int(model.config.get('analytic_predictor_rounds',0))
    correction_rounds=model.config.get('unroll',4)
    if predictor_rounds<0 or predictor_rounds>3:raise ValueError('Bounded analytic predictor budget required')
    observe_seed=getattr(model,'_seed_stage_observer',None)
    if observe_seed is not None:observe_seed(current,tx,tq)
    for iteration in range(predictor_rounds+correction_rounds):
        # Advance the actual state/contact iterate before the shared network.
        # All stages own one physical interval, with no native I/O between them.
        iteration_learned=learned and iteration>=predictor_rounds
        # The previous evaluated row contributes its tangent dual through
        # context; its other readout/metric arrays have no later consumer.
        if iteration_learned and model.direct_response is not None:
            from .direct_acceptance import residual_at_seed,choose as direct_choose
            if updated is None:
                raise RuntimeError('Direct response needs its first-order seed rows')
            seed_contact=updated
            impulse_head=getattr(scene,'contact_impulse_force_readout',None)
            if inertial and impulse_head is not None:
                from .contact_impulse import moving_tangent_residual,soft_seed_residual
                soft=updated['soft_rows']
                if scene.metadata.get('contact_impulse_force_scope')=='full':
                    learned_soft=soft_seed_residual(scene,start,context.contacts,impulse_head)
                    residual=updated['residual']-soft['residual']*scene.dof+learned_soft
                else:
                    residual=updated['residual']+moving_tangent_residual(scene,start,context.contacts,impulse_head,soft)
                seed_contact={**updated,'residual':residual}
            force_features=residual_at_seed(scene,current,getattr(context,'material_start',start),tx,tq,dt,seed_contact,
                                            include_material=not omit_material_seed)
            # Pure geometry establishes the graph; no metric term list is read.
            potential=(seed_contact['raw_depth'][0]+2*scene.geometry_oracle.motion_budget>=0)
            scene.update_graph(context.contacts.owners,potential)
            response=model.direct_response
            mass_compliance=(w@w).detach() if response.contact_trust or (inertial and response.seed_preconditioned) else None
            seed_inverse=None
            if response.seed_preconditioned:
                seed_inverse=mass_compliance if inertial else (w@baseline@w).detach()
            update=model.direct_response(model.protected_response.hierarchy,scene,current,start,dt,
                residual=force_features,contact=seed_contact,seed_inverse=seed_inverse,
                mass_inverse=mass_compliance/dt**2 if response.contact_trust else None)
            model.direct_response.record_proposal(scene,current,update,move)
            articulated_path=None
            if inertial:
                endpoint=move(scene,current,update,torch.ones_like(current.x[...,0]))
                coupled_grasp_change = None
                plane=getattr(scene,'rigid_plane_geometry',None)
                if plane is not None:
                    endpoint,plane_velocity,plane_mask,plane_impact=plane.propose(scene.rigid_plane_readout,start,endpoint,
                        force,torque,dt,context.contacts,context.depth0)
                if joint_packet is not None:
                    joint_value,_,_=joint_head(joint_packet,response.last_latent,dt)
                    plan=joint_packet['plan']
                    endpoint=drive.apply(plan,joint_value,endpoint,carrier=joint_carrier)
                    reactive_payload = scene.metadata.get('prismatic_contact_payload')
                    if reactive_payload is not None and context.contacts.rigid_count:
                        if scene.metadata.get('couple_rigid_grasp_load', False):
                            endpoint, joint_value, coupled_grasp_change = drive.couple_rigid_grasp(
                                scene, start, endpoint, joint_packet, joint_value, joint_carrier,
                                context.contacts.rigid, reactive_payload, dt,
                                scene.metadata.get('rigid_grasp_normal_sweeps', 1))
                        else:
                            free_value = joint_value
                            for sweep in range(scene.metadata.get('prismatic_contact_sweeps', 1)):
                                corrected_value = drive.react_to_rigid_load(
                                    scene, start, endpoint, joint_packet, joint_value, context.contacts.rigid,
                                    reactive_payload, dt, free_value=free_value if sweep else None)
                                if corrected_value is joint_value:
                                    break
                                joint_value = corrected_value
                                endpoint = drive.apply(plan, joint_value, endpoint, carrier=joint_carrier)
                    if scene.metadata.get('coupled_shell_contact_load', False):
                        endpoint, joint_value = drive.couple_shell_contact_load(
                            scene, endpoint, context.contacts, joint_value, joint_packet, joint_carrier, dt)
                    elif scene.metadata.get('reactive_surface_load', False):
                        corrected_value = drive.react_to_surface_load(
                            scene, start, endpoint, joint_packet, joint_value, context.contacts, dt)
                        if corrected_value is not joint_value:
                            joint_value = corrected_value
                            endpoint = drive.apply(plan, joint_value, endpoint, carrier=joint_carrier)
                    articulated_path=(plan,joint_packet['position'],joint_value,joint_carrier)
                # The port head writes only soft particles. Both position
                # and terminal velocity are replaced by the strain readout.
                port_head=getattr(response,'contact_port_readout',None)
                if port_head is not None and contact_port_active and not replaces_port_material:
                    from .contact_port_supervision import readout_ports
                    packet=readout_ports(scene,start)
                    if packet:
                        pose_velocity=(endpoint.x-start.x)/dt
                        pose_omega=so3.log(so3.multiply(endpoint.q,so3.conjugate(start.q)))/dt
                        base=response.last_seed_velocity+response.last_velocity
                        velocities=torch.where(scene.body[None,:,None],pose_velocity,base[...,:3])
                        spins=torch.where(scene.body[None,:,None],pose_omega,base[...,3:])
                        candidate=State(endpoint.x,endpoint.q,velocities,spins)
                        shift,rate=port_head(start,candidate,response.last_latent,scene.movable,packet,dt)
                        endpoint=State(endpoint.x+shift,endpoint.q,endpoint.v,endpoint.omega,endpoint.history)
                        response.last_velocity=response.last_velocity+torch.cat((rate,torch.zeros_like(rate)),-1)
                if scene.inertial_coupled_readout:
                    predicted_rate=response.last_seed_velocity+response.last_velocity
                    if coupled_grasp_change is not None:
                        owner = scene.metadata['prismatic_contact_payload']
                        indices = scene.joint_spec.owners.new_tensor([owner])
                        predicted_rate = predicted_rate.index_add(1, indices, coupled_grasp_change[:, None])
                    if coupled_chart is not None:
                        from .coupled_stack_support import apply
                        endpoint, predicted_rate = apply(scene.coupled_stack_support, scene.material_momentum_geometry,
                                                         coupled_chart, scene, start, endpoint, predicted_rate, dt,
                                                         contacts=context.contacts if scene.metadata.get(
                                                             'causal_stack_support', False) else None)
                    elif passive_chart is not None:
                        from .passive_volume_support import apply
                        endpoint, predicted_rate = apply(scene.passive_volume_support, scene.material_momentum_geometry,
                                                         passive_chart, start, endpoint, predicted_rate, dt)
                    elif use_bulk:
                        endpoint,predicted_rate,bulk_shape_scale=attach(
                            bulk_head,scene.material_momentum_geometry,scene,start,endpoint,predicted_rate,dt,
                            contacts=context.contacts,finer_readout=finer_readout)
                        bulk_readout_applied=True
                        if protect_bulk_shape and material_plan is not None:
                            endpoint, predicted_rate, volumetric_shape_scale, _ = bound_deformation(
                                scene, start, endpoint, predicted_rate, material_plan)
                    elif material_plan is not None:
                        endpoint, predicted_rate, volumetric_shape_scale, _ = bound_deformation(
                            scene, start, endpoint, predicted_rate, material_plan)
                    jaw_drive_allowance = scene.metadata.get('soft_jaw_drive_overlap_m')
                    if jaw_drive_allowance is not None and joint_packet is not None:
                        jaw_value = drive.react_to_surface_load(
                            scene, start, endpoint, joint_packet, joint_value, context.contacts, dt,
                            jaws=scene.soft_jaw_drive_owners, allowance=jaw_drive_allowance,
                            damp_closing=scene.metadata.get('damp_soft_jaw_drive_load', False))
                        if jaw_value is not joint_value:
                            endpoint = drive.apply(plan, jaw_value, endpoint, carrier=joint_carrier)
                            joint_value = jaw_value
                            articulated_path = plan, joint_packet['position'], joint_value, joint_carrier
                    if scene.metadata.get('predict_shell_grasp_transport', False):
                        from .shell_contact_stability import balance_shell_jaw_pressure, project_shell_contact_transport

                        pressure_shift = scene.metadata.get('balance_shell_jaw_pressure_m')
                        if pressure_shift is not None:
                            endpoint = balance_shell_jaw_pressure(scene, endpoint, context.contacts, pressure_shift)
                        endpoint = project_shell_contact_transport(
                            scene, start, endpoint, context.contacts, valid, dt)
                    if scene.metadata.get('project_passive_shell_momentum', False):
                        from .shell_contact_stability import project_passive_momentum
                        drive_work = None
                        if joint_packet is not None and scene.metadata.get('bound_shell_drive_work', False):
                            drive_work = joint_packet, joint_value
                        endpoint, predicted_rate = project_passive_momentum(
                            scene, start, endpoint, predicted_rate, context.contacts, force, dt, drive=drive_work)
                    if scene.metadata.get('bound_pinned_shell_energy', False):
                        from .shell_contact_stability import bound_pinned_shell_energy
                        endpoint, predicted_rate = bound_pinned_shell_energy(
                            scene, start, endpoint, predicted_rate, context.contacts, force, dt)
                    if (scene.metadata.get('damp_pinned_shell_material', False)
                            or scene.metadata.get('damp_shell_strain_rates', False)):
                        from .shell_contact_stability import damp_pinned_shell_material
                        material_start = (context.material_start if scene.metadata.get(
                            'damp_moving_shell_strain', False) else None)
                        endpoint, predicted_rate = damp_pinned_shell_material(
                            scene, start, endpoint, predicted_rate, dt, material_start=material_start)
                    mixed_support = getattr(scene, 'mixed_rigid_support_readout', None)
                    if mixed_support is not None and context.contacts.rigid_count:
                        from .rigid_support_readout import correct_endpoint
                        packet = {**seed_contact['rigid_rows'], 'start_depth': context.rigid.depth0}
                        endpoint, predicted_rate = correct_endpoint(
                            scene, start, endpoint, predicted_rate, context.contacts.rigid, packet, dt, mixed_support,
                            excluded=None if coupled_chart is None else coupled_chart.top[3])
                    grasp_owner = scene.metadata.get('rigid_grasp_contact_owner')
                    if grasp_owner is not None and context.contacts.rigid_count:
                        from .rigid_support_readout import project_grasp_friction,project_grasp_normal
                        if (scene.metadata.get('project_rigid_grasp_normal', False)
                                and not scene.metadata.get('couple_rigid_grasp_load', False)):
                            endpoint, predicted_rate = project_grasp_normal(
                                scene, endpoint, predicted_rate, context.contacts.rigid, grasp_owner, dt,
                                sweeps=scene.metadata.get('rigid_grasp_normal_sweeps', 1))
                        endpoint, predicted_rate = project_grasp_friction(
                            scene, start, endpoint, predicted_rate, context.contacts.rigid, grasp_owner, dt,
                            include_spin=scene.metadata.get('project_rigid_grasp_spin', False),
                            include_torsion=scene.metadata.get('project_rigid_grasp_torsion', False))
                    supported_owner = scene.metadata.get('passive_support_momentum_owner')
                    if supported_owner is not None and context.contacts.rigid_count:
                        from .rigid_support_readout import constrain_unloaded_support
                        endpoint, predicted_rate = constrain_unloaded_support(
                            scene, start, endpoint, predicted_rate, context.contacts.rigid, supported_owner, dt, force,
                            torque, material_contacts=(context.contacts if scene.metadata.get(
                                'guard_unloaded_support_against_material', False) else None))
                    if supported_owner is not None and scene.metadata.get('bound_free_rigid_momentum', False):
                        from .rigid_support_readout import bound_free_rigid_momentum
                        endpoint, predicted_rate = bound_free_rigid_momentum(
                            scene, start, endpoint, predicted_rate, context.contacts, supported_owner, dt, force, torque)
                    if grasp_owner is not None and scene.metadata.get('bound_unilateral_grasp_momentum', False):
                        from .rigid_support_readout import bound_unilateral_grasp_momentum
                        endpoint, predicted_rate = bound_unilateral_grasp_momentum(
                            scene, start, endpoint, predicted_rate, context.contacts, grasp_owner, dt, force)
                    if supported_owner is not None and scene.metadata.get('bound_rigid_shell_rebound', False):
                        from .rigid_support_readout import bound_shell_rebound
                        endpoint, predicted_rate = bound_shell_rebound(
                            scene, start, endpoint, predicted_rate, context.contacts, supported_owner, dt)
                    if supported_owner is not None and scene.metadata.get('dissipate_pinned_shell_contact', False):
                        from .shell_contact_stability import dissipate_rigid_shell_contact
                        endpoint, predicted_rate = dissipate_rigid_shell_contact(
                            scene, start, endpoint, predicted_rate, context.contacts, supported_owner, dt)
                    shell_support = getattr(scene, 'shell_payload_support', None)
                    if shell_support is not None:
                        from .shell_payload_support import apply as apply_shell_support
                        predicted_endpoint, predicted_rate = apply_shell_support(
                            shell_support, scene, start, endpoint, predicted_rate, context.contacts, dt)
                        if predicted_endpoint is not endpoint:
                            scene.metadata['shell_payload_support_attempts'] = 1 + scene.metadata.get(
                                'shell_payload_support_attempts', 0)
                        endpoint = predicted_endpoint
                    if supported_owner is not None and scene.metadata.get('balance_free_shell_payload', False):
                        from .shell_contact_stability import balance_free_shell_payload
                        endpoint, predicted_rate = balance_free_shell_payload(
                            scene, start, endpoint, predicted_rate, context.contacts, supported_owner, force, dt)
                    # Keep the learned velocity/pose quadrature, while the
                    # transport comes from the actual accepted, repaired pose.
                    pose_rate=torch.cat(((endpoint.x-start.x)/dt,
                        so3.log(so3.multiply(endpoint.q,so3.conjugate(start.q)))/dt),-1)
                    if plane_mask is not None:
                        predicted_rate=torch.where(plane_mask[...,None],plane_velocity,predicted_rate)
                    response.last_velocity=predicted_rate-pose_rate
                    if articulated_path is not None:
                        response.last_velocity=response.last_velocity.index_fill(1,plan['owners'][:,1],0.)
                update=torch.cat((endpoint.x-anchor.x,so3.log(so3.multiply(endpoint.q,so3.conjugate(anchor.q)))),-1)
                current=anchor
            can_repair_surfaces = (scene.metadata.get('contract')=='elastic_surface_joint_contact_v38' or
                                   (hasattr(context.contacts, 'self_snapshot') and
                                    scene.metadata.get('coupled_surface_overlap_repair',False)))
            repair_inverse=(mass_compliance/dt**2 if scene.inertial_coupled_readout and response.contact_trust
                            and can_repair_surfaces else None)
            rigid_repair=(mass_compliance/dt**2 if mass_compliance is not None and scene.inertial_coupled_readout
                          and physics is None and scene.metadata.get('repair_rigid_overlap',False)
                          and not torch.is_grad_enabled() else None)
            if (repair_inverse is not None and articulated_path is not None and
                    not scene.metadata.get('repair_articulated_contact', False)):
                repair_inverse=repair_inverse.index_fill(1,plan['owners'][:,1],0.)
            if scene.metadata.get('couple_shell_drive_repair', False) and not torch.is_grad_enabled():
                context.shell_drive_packet = joint_packet if articulated_path is not None else None
            current,good,used=direct_choose(scene,current,start,update,physics=physics,context=context,
                stop_after_acceptance=(
                    scene.metadata.get('contract')=='elastic_surface_joint_contact_v38'
                    or scene.metadata.get('skip_consumed_self_contact_rays',False)
                    or rigid_repair is not None
                ) and model.config.get('direct_short_circuit_inference',True),has_advanced_seed=not inertial,
                repair_inverse_mass=repair_inverse,rigid_repair_inverse_mass=rigid_repair,
                articulated_path=articulated_path,
                support_target=tx if scene.inertial_volume_support and not skip_legacy_support else None,
                material_plan=material_plan,
                admit=getattr(scene,'inertial_steady_admission',None) if inertial else None)
            model.direct_response.last_scale=context.direct_advance_scale if inertial else used
            valid=valid&good
            selected=good[:,None].expand_as(roots)|~scene.movable[None]
            if retain_accepted:progressed=progressed|selected
            minimum=torch.minimum(minimum,used)
            from .linearization_mode import first_order_rows
            with torch.no_grad(), first_order_rows():
                updated=(evaluate_rows(scene,current,start,context,terminal=True)
                         if compact_direct_rows or compact_surface_terminal
                         else evaluate_rows(scene,current,start,context))
            if scene.inertial_volume_support and not skip_legacy_support:
                from .inertial_motion_readout import support_velocity
                response.last_velocity=support_velocity(
                    scene,context.contacts,updated['soft_rows']['raw_depth'],response.last_velocity,current)
            if inertial:valid=valid&updated['valid'].all(-1)
            if not compact_direct_rows:context.dual_t=updated['tangent_force']
            if physics is not None and hasattr(physics,'update_internal'):physics.update_internal(scene,current,context,updated)
            iterations.append({'phase':'neural_correction','input_contract':model.direct_response.input_contract,
                'network_H':0,'network_gram':0,'network_full_merit':0,
                'geometric_candidates':context.direct_geometric_trials,'selected':selected.detach()})
            continue
        updated=None
        residual,metric,contact=evaluate_system(scene,current,start,tx,tq,context)
        if residual_branches is not None:
            branches = {'contact_active': contact['active'].detach()}
            if 'topology_active' in contact:
                branches['contact_graph_active'] = contact['topology_active'].detach()
            for name in ('rigid_rows', 'soft_rows', 'self_rows'):
                contact_rows = contact.get(name, {})
                if 'active' in contact_rows:
                    branches[f'{name}_active'] = contact_rows['active'].detach()
                if 'damping_active' in contact_rows:
                    branches[f'{name}_normal_damping'] = (contact_rows['damping_active'] > 0).detach()
                if 'friction_sliding' in contact_rows:
                    branches[f'{name}_friction_sliding'] = contact_rows['friction_sliding'].detach()
            joint_rows = contact.get('joint_rows', {})
            if 'bound_lower' in joint_rows:
                branches['joint_limit_side'] = joint_rows['bound_lower'].detach()
            if len(getattr(scene, 'tets', ())) and (model.residual_tet_volume_barrier or model.residual_tet_distortion_activation):
                from .mixed_physics import tet_distortion
                from .multirate_objective import RolloutObjective

                gradient = RolloutObjective.deformation_gradient(current.x.detach(), scene.tets, scene.tet_Dm)
                determinant = torch.linalg.det(gradient)
                if model.residual_tet_volume_barrier:
                    branches['tet_volume_barrier_active'] = determinant < model.residual_tet_volume_barrier
                if model.residual_tet_distortion_activation:
                    branches['tet_distortion_active'] = tet_distortion(gradient, determinant) > model.residual_tet_distortion_activation
            residual_branches.append(branches)
        if residual_iterations:
            # Differentiate the same frozen incremental potential that certifies
            # the line search, in the actual update chart at the current pose.
            graph = torch.is_grad_enabled()
            with torch.enable_grad():
                delta = torch.zeros_like(residual, requires_grad=True)
                sample = move(scene,current,delta,torch.ones_like(feedback))
                energy = merit_function(scene,sample,start,tx,tq,context,contact).sum()
                residual, = torch.autograd.grad(energy,delta,create_graph=graph)
        metric_gradient = residual_iterations and graph and (
            getattr(scene, 'residual_material_metric_gradient', False)
            or getattr(scene, 'residual_rigid_geometric_metric', False)
            or getattr(scene, 'residual_live_surface_port_jacobian', False)
            or getattr(scene, 'residual_live_surface_row_metric', False)
            or getattr(scene, 'residual_live_self_row_metric', False))
        blocks = metric.diagonal
        white = w @ (blocks if metric_gradient else blocks.detach()) @ w
        white = white + torch.diag_embed((~scene.dof).to(w.dtype))[None] + 1e-6 * eye
        inverse = torch.linalg.inv_ex(white, check_errors=False)
        baseline = inverse.inverse if metric_gradient else inverse.inverse.detach()
        inverse_blocks = w @ baseline @ w if optimizer_inference else None
        if scene.metadata.get('mimic_metric_tangent',model.config.get('mimic_metric_tangent',False)) and getattr(scene,'mimic_spec',None) is not None:
            from .mimic_constraint import Tangent
            tangent=Tangent(scene,current,inverse_blocks=inverse_blocks if optimizer_inference else w@baseline@w)
        else:tangent=None if physics is None else physics.tangent(scene,current)
        if tangent is not None:residual=tangent.dual(residual);valid=valid&tangent.valid
        scene.update_graph(context.contacts.owners,contact.get('topology_active',contact['active'])[0])
        unprojected=-((inverse_blocks if optimizer_inference else w@baseline@w)@residual[...,None])[...,0]
        physical=unprojected;last_physical=physical
        if tangent is not None:physical=tangent.primal(physical);last_physical=physical
        relation=(encode_relations(scene,current,start,context,contact,feedback)
            if iteration_learned or (not residual_iterations and not getattr(scene,'fast_inference_assembly',False)) else None)
        from .residual_backward import freeze as freeze_residual
        response_residual=residual.detach() if not residual_iterations and freeze_residual(model.config,scene.metadata.get('contract')) and torch.is_grad_enabled() else residual
        separate=not residual_iterations and bool(scene.metadata.get('separate_coarse_ray_step',False))
        if separate and not model.config.get('contact_metric_ray_step',False):
            raise ValueError('Separate subspace proposals require the final physical curvature ray check')
        network_state=current
        if iteration_learned and predictor_rounds:
            network_state=State(current.x,current.q,(current.x-start.x)/dt,
                so3.log(so3.multiply(current.q,so3.conjugate(start.q)))/dt,current.history)
        if residual_iterations:
            if not optimizer_inference:
                inverse_blocks = w @ baseline @ w
            network_residual = residual
            coarse_r = torch.zeros_like(residual)
            coarse_response = None
            if model.config.get('residual_constraint_coarse', False) and scene.metadata.get('joint_tree_coarse_modes'):
                from .articulation_coarse import augment
                from .protected_response import ProtectedCoarse, metric_action
                complete_tree = bool(model.config.get('residual_constraint_complete_tree', False))
                columns = augment(scene, current, make_coarse(scene, current), metric, residual,
                                  differentiable=True, complete_tree=complete_tree)
                coarse_response = ProtectedCoarse(scene, metric, columns.blocks,
                                                  maximum_columns=36 if complete_tree else 24, differentiable=True)
                coarse_r = coarse_response(residual)
                network_residual = residual - metric_action(metric, coarse_r)
                valid = valid & coarse_response.valid
            if not optimizer_inference or coarse_response is not None:
                unprojected = -(inverse_blocks @ network_residual[..., None]).squeeze(-1)
            if iteration_learned and optimizer_inference and optimizer_features is None:
                optimizer_features = optimizer.step_features(scene, network_residual)
            update = optimizer(scene, network_residual, unprojected, inverse_blocks, relation,
                               previous_residual, accepted_displacement, feedback, dt,
                               step_features=optimizer_features) if iteration_learned else unprojected
            if coarse_response is not None:
                update = update - coarse_response(metric_action(metric, update)) - coarse_r
            ok = torch.isfinite(update).all((1,2))
            residual_sizes.append(physical.detach().norm(dim=-1).amax(-1))
        else:
            raw_coarse=make_coarse(scene,current)
            if scene.metadata.get('joint_tree_coarse_modes'):
                from .articulation_coarse import augment
                raw_coarse=augment(scene,current,raw_coarse,metric,response_residual)
            response=protected_update(model,scene,network_state,metric,raw_coarse,response_residual,w,baseline,relation,physical,dt,iteration_learned,return_parts=separate)
            update,coarse_r,ok=response[:3]
            protected_part=response[3] if separate else None
        # The constrained tangent can change a proposal's energy curvature.
        # Scale the actual constrained direction, rather than projecting a
        # previously scaled unconstrained direction afterwards.
        if tangent is not None:update=tangent.primal(update);coarse_r=tangent.primal(coarse_r)
        if separate:
            from .metric_ray_step import scale_proposal
            if tangent is not None:protected_part=tangent.primal(protected_part)
            complement=update-protected_part
            protected_part,protected_valid,protected_detail=scale_proposal(scene,metric,response_residual,protected_part)
            complement,complement_valid,complement_detail=scale_proposal(scene,metric,response_residual,complement)
            update=protected_part+complement;ok=ok&protected_valid&complement_valid
            separate_ray_scales.append({'protected':protected_detail,'complement':complement_detail})
        if model.config.get('contact_metric_ray_step',False):
            from .metric_ray_step import scale_proposal
            update,ray_valid,ray_detail=scale_proposal(scene,metric,response_residual,update,
                differentiate=residual_iterations and model.config.get('residual_live_metric_ray', False))
            ok=ok&ray_valid;metric_ray_scales.append(ray_detail)
        inverse_valid=(inverse.info==0).all(-1)
        contact_valid=contact['valid'].all(-1)
        valid=valid&ok&inverse_valid&contact_valid
        extent=torch.cat((update[...,:3]/scene.length,update[...,3:]),-1).norm(dim=-1)
        radius=model.config.get('trust_radius',.1)
        if scene.component_batch:
            from .component_batch import layout
            groups=layout(scene);maximum=extent.new_zeros(len(extent),groups.count).scatter_reduce(1,groups.labels[None].expand_as(extent),extent,reduce='amax',include_self=True)
            scale=(radius/maximum.clamp_min(radius)).clamp_max(1)
            update=update*scale[:,groups.labels,None]
        for ids in (() if scene.component_batch else scene.interaction_entities):
            scale=(radius/extent[:,ids].amax(-1,keepdim=True).clamp_min(radius)).clamp_max(1)
            update=update.index_copy(1,ids,update[:,ids]*scale[...,None])
        update=update*model.config.get('relaxation',.8)
        if differentiable_ray:
            from .metric_ray_step import scale_global_proposal
            update, ray_scale = scale_global_proposal(metric, residual, update)
            metric_proposal_scales.append(ray_scale.detach())
        acceptance_labels=None
        prepared_geometric=None
        if model.config.get('contact_activation_ray_step',False):
            from .contact_activation_step import scale_proposal as activation_scale
            grouping=acceptance_groups if physics is None else physics.acceptance_groups
            if physics is not None and hasattr(physics,'proposal_scale'):
                prepared_geometric=physics.proposal_scale(scene,current,update)
                if prepared_geometric is not None:update=update*prepared_geometric[0][...,None]
            with torch.no_grad():
                full=move(scene,current,update,torch.ones_like(current.x[...,0]))
                _,travel=scene.geometry_oracle.motion(current,full)
                options={'metric_active':contact['topology_active']} if 'topology_active' in contact else {}
                acceptance_labels=grouping(scene,context.contacts,contact['raw_depth'],travel,labels=True,**options)
            update,activation_valid,activation_detail=activation_scale(scene,current,context,contact,metric,response_residual,update,acceptance_labels)
            valid=valid&activation_valid;activation_ray_scales.append(activation_detail)
        choices={'physics':physics,'remaining_motion_scale':bool(model.config.get('contact_motion_ray_step',False))}
        if residual_iterations:
            choices['global_merit'] = True
        if acceptance_labels is not None:choices.update(acceptance_labels=acceptance_labels,prepared_geometric=prepared_geometric,geometry_prepared=True)
        chosen,selected,used=choose(scene,current,start,update,tx,tq,context,contact,alphas,**choices)
        if residual_iterations:
            from .mixed_solver import iterate_displacement
            previous_residual = network_residual
            accepted_displacement = iterate_displacement(current, chosen)
            with torch.no_grad():
                before = merit_function(scene, current, start, tx, tq, context, contact).sum(-1)
                after = merit_function(scene, chosen, start, tx, tq, context, contact).sum(-1)
                merit_changes.append(torch.stack((before, after), -1))
                residual_ray_choices.append(context.selected_line_search_ray)
        small=(physical[...,:3].abs().amax(-1)<=scene.length*5e-7)&(physical[...,3:].abs().amax(-1)<=2e-6)
        small=small&(coarse_r[...,:3].abs().amax(-1)<=scene.length*5e-7)&(coarse_r[...,3:].abs().amax(-1)<=2e-6)
        dual_change=(contact['tangent_force']-context.dual_t).norm(dim=-1)/context.rho_t.clamp_min(1e-30)
        internal_small=physics.internal_dual_small(scene,current,context,contact) if physics is not None and hasattr(physics,'internal_dual_small') else torch.ones_like(small)
        if scene.fast_rigid_contact:
            bad=(dual_change>scene.length*5e-7).long()
            owners=context.contacts.owners
            values=bad[:,:,None].expand(-1,-1,owners.shape[1])*(owners>=0)[None]
            counts=(~internal_small).long().index_add(1,owners.clamp_min(0).flatten(),values.flatten(1,2))
            ids=scene.interaction_id
            primal_bad=torch.zeros_like(counts).index_add(1,ids,(~small).long())
            dual_bad=torch.zeros_like(counts).index_add(1,ids,(counts>0).long())
            stationary=primal_bad[:,ids]==0;dual_fixed=dual_bad[:,ids]==0
            dual_only|=stationary&~dual_fixed;selected|=stationary;roots|=stationary&dual_fixed
        else:
            from .contact_stationarity import incident_stationary
            dual_small=incident_stationary(context.contacts.owners,dual_change,internal_small,scene.length*5e-7)
            for ids in scene.interaction_entities:
                stationary=small[:,ids].all(-1,keepdim=True)
                dual_fixed=dual_small[:,ids].all(-1,keepdim=True)
                dual_only[:,ids]|=stationary&~dual_fixed
                selected[:,ids]|=stationary
                roots[:,ids]|=stationary&dual_fixed
        if not allow_stall:valid=valid&selected.all(-1)
        if retain_accepted:progressed|=selected
        if scene.metadata.get('compact_numerical_diagnostics',False):
            iterations.append({'phase':'neural_correction' if iteration_learned else 'analytic_predictor',
                'selected':selected.detach(),'maximum_physical':physical.detach().abs().amax(),
                'maximum_update':update.detach().abs().amax(),
                'inverse_valid':inverse_valid.detach(),'response_valid':ok.detach(),
                'contact_valid':contact_valid.detach(),
                'tangent_valid':True if tangent is None else tangent.valid.detach()})
        else:
            iterations.append({'phase':'neural_correction' if iteration_learned else 'analytic_predictor',
                'inverse_valid':bool((inverse.info==0).all()),'response_valid':bool(ok.all()),'contact_valid':bool(contact['valid'].all()),'selected':selected.detach().cpu().tolist(),'maximum_physical':float(physical.abs().max()),'maximum_update':float(update.abs().max())})
        current=chosen
        if model.direct_response is not None:
            from .linearization_mode import first_order_rows
            with torch.no_grad(), first_order_rows():
                updated=evaluate_rows(scene,current,start,context)
        else:
            updated=evaluate_rows(scene,current,start,context)
        if not fixed_friction:
            context.dual_t=updated['tangent_force']
        if physics is not None and hasattr(physics,'update_internal'):physics.update_internal(scene,current,context,updated)
        feedback=torch.where(selected,torch.where(used>0,used,1.),0.)
        minimum=torch.minimum(minimum,feedback[:,scene.movable].amin(-1))
    result=State(current.x,current.q,(current.x-start.x)/dt,so3.log(so3.multiply(current.q,so3.conjugate(start.q)))/dt)
    if allow_stall:valid=valid&(progressed if retain_accepted else selected).all(-1)
    if hasattr(context,'geometric_step_valid'):valid=valid&context.geometric_step_valid
    if hasattr(context,'motion_step_valid'):valid=valid&context.motion_step_valid
    pack_step_checks=((compact_direct_rows or torch.cuda.is_current_stream_capturing()) and result.x.is_cuda
                      and scene.metadata.get('packed_rigid_step_checks',False))
    state_fields=(result.x,result.q,result.v,result.omega)
    if pack_step_checks:
        finite=torch.isfinite(torch.cat(state_fields,dim=-1)).all()
    else:
        finite=bool(torch.stack([torch.isfinite(value).all() for value in state_fields]).all())
    valid=valid&finite
    if bounded_target:
        final_motion_valid,final_travel=oracle.motion(start,result)
        valid=valid&final_motion_valid
    final_physics_valid=torch.ones_like(valid)
    if physics is not None:
        final_physics_valid=physics.valid_state(scene,result)
        if repair_enabled:final_physics_valid=final_physics_valid&material_path(scene,reference,result)
        valid=valid&final_physics_valid
    output=State(*(torch.where(valid[:,None,None],getattr(result,key),getattr(start,key)) for key in ('x','q','v','omega')))
    if fixed_friction:
        # Keep the substep's objective fixed, then publish the final force
        # for subsequent substeps through the accepted-history update.
        context.dual_t = updated['tangent_force']
    if physics is not None:output=physics.finish(scene,start,output,context,valid)
    physical_gap=context.contacts.physical_margin[None]-updated['raw_depth']
    minimum_gap=physical_gap.min() if physical_gap.numel() else None
    if minimum_gap is not None and not pack_step_checks:minimum_gap=float(minimum_gap)
    diagnostic={'accepted':valid,'iterations':iterations,'finite':finite,'min_alpha':minimum,'rejected_entities':~selected,'rejected_physical_step':last_physical,'numerical_root_entities':roots,'dual_only_iterations':dual_only,'minimum_contact_normal_physical_separation':minimum_gap,'contacts':len(context.contacts.owners),'collision_generation':context.contacts.generation,'full_vbd_calls':0,'contact_safety':'BOUNDED_MOTION_WITH_EXPANDED_DETECTION_GAP; FINITE_MATERIAL_PENETRATION_ALLOWED','architecture':model.architecture_id}
    if residual_iterations:
        diagnostic['implicit_merit_before_after'] = torch.stack(merit_changes, 1)
        diagnostic['preconditioned_residual_max'] = torch.stack(residual_sizes, 1)
        diagnostic['implicit_line_search_ray'] = torch.stack(residual_ray_choices, 1)
        if residual_branches is not None:
            diagnostic['residual_branches'] = residual_branches
        if differentiable_ray:
            diagnostic['implicit_metric_ray_scale'] = torch.stack(metric_proposal_scales, 1)
        if scene.metadata.get('residual_tet_volume_path_limiter', False):
            diagnostic['residual_tet_volume_path_recoveries'] = getattr(context, 'residual_tet_volume_path_recoveries', 0)
        if scene.metadata.get('residual_tet_volume_margin_recovery', False):
            diagnostic['residual_tet_volume_margin_recoveries'] = getattr(context, 'residual_tet_volume_margin_recoveries', 0)
        if scene.metadata.get('residual_crossing_transport_recovery'):
            diagnostic['residual_crossing_transport_recoveries'] = getattr(context, 'residual_crossing_recoveries', 0)
        if scene.metadata.get('residual_self_path_transport_recovery'):
            diagnostic['residual_self_path_transport_recoveries'] = getattr(context, 'residual_path_recoveries', 0)
        if scene.metadata.get('residual_coupled_shell_recovery'):
            diagnostic['residual_coupled_shell_recoveries'] = getattr(context, 'residual_coupled_shell_recoveries', 0)
        if scene.metadata.get('residual_shell_boundary_carrier'):
            diagnostic['residual_boundary_carrier_accepted'] = boundary_carrier_accepted
        if scene.metadata.get('trace_residual_self_admission'):
            snapshot = getattr(candidates, 'self_snapshot', None)
            diagnostic['residual_ray_admission'] = getattr(context, 'residual_ray_admission', [])
            diagnostic['terminal_self_admission'] = getattr(snapshot, 'endpoint_self_checks', {})
        if surface_planes or surface_boxes:
            diagnostic['live_surface_witness_rows'] = getattr(candidates, 'live_surface_witness_rows', 0)
        if plane_temperature is not None:
            diagnostic['regularized_plane_witness_rows'] = getattr(candidates, 'regularized_plane_witness_rows', 0)
        if box_temperature is not None:
            diagnostic['regularized_box_witness_rows'] = getattr(candidates, 'regularized_box_witness_rows', 0)
        if hasattr(context, 'residual_winding_travel'):
            diagnostic['maximum_accumulated_body_rotation_rad'] = context.residual_winding_travel.amax(-1)
    if pack_step_checks:diagnostic['_rigid_step_checks_on_device']=True
    if model.config.get('terminal_velocity_correction', False):
        diagnostic['physical_contact_gap'] = physical_gap
    diagnostic.update(predictor_motion_valid=predictor_motion_valid.detach(),
        predictor_physics_domain_valid=predictor_physics_valid.detach(),
        predictor_maximum_surface_travel=forecast_travel.detach().amax(-1),
        analytic_predictor_rounds_executed=predictor_rounds,
        analytic_warm_search_executed=not inertial,
        final_physics_domain_valid=final_physics_valid.detach())
    if predictor_rejection is not None:
        diagnostic['predictor_rejection'] = predictor_rejection
    if plane_mask is not None:
        plane_count,impact_count=plane_mask.sum(),plane_impact.sum()
        diagnostic['rigid_plane_readout_bodies']=plane_count if pack_step_checks else int(plane_count)
        diagnostic['rigid_plane_impact_bodies']=impact_count if pack_step_checks else int(impact_count)
    if bulk_readout_applied:
        diagnostic['material_momentum_readout_applied']=True
        diagnostic['material_momentum_shape_scale']=bulk_shape_scale.detach()
        diagnostic['analytic_strain_seed_omitted']=omit_material_seed
        diagnostic['legacy_material_support_omitted']=skip_legacy_support
    if coupled_chart is not None:
        diagnostic['coupled_stack_support_applied']=True
    if volumetric_shape_scale is not None:
        diagnostic['volumetric_shape_scale']=volumetric_shape_scale.detach()
    if warm_diagnostic is not None:diagnostic['contact_aware_warm_start']=warm_diagnostic
    if inertial:
        diagnostic['direct_trial_checks']=context.direct_trial_checks
        diagnostic['rigid_overlap_repair_sweeps']=context.rigid_overlap_repair_sweeps
        diagnostic['compact_rigid_direct_rows']=compact_direct_rows
        diagnostic['compact_surface_terminal_rows']=compact_surface_terminal
        diagnostic['rigid_accepted_geometry_reused']=hasattr(context,'rigid_accepted_geometry')
        if hasattr(context,'pinned_shell_box_lift'):
            diagnostic['pinned_shell_box_lift'] = context.pinned_shell_box_lift
        if hasattr(context,'rigid_table_lift'):
            diagnostic['rigid_table_lift'] = context.rigid_table_lift
        if physics is None and scene.metadata.get('rigid_static_support_velocity',False):
            diagnostic['rigid_support_contact']={'start_depth':context.depth0,
                **{key:updated[key] for key in ('active','normal_load','surface')}}
        if joint_packet is not None:diagnostic['inertial_joint_chart_bodies']=len(joint_packet['plan']['rows'])
    if bounded_target:
        diagnostic.update(inertial_forecast_is_target_only=True,
            final_motion_domain_valid=final_motion_valid.detach(),
            final_maximum_surface_travel=final_travel[:,scene.movable].amax(-1).detach())
    if repair_enabled:
        repairs=getattr(context,'contact_repairs',[])
        auxiliary=getattr(context,'contact_repair_loss',start.x.new_zeros(()))
        diagnostic.update(contact_acceptance='finite_oriented_overlap_with_local_repair',
            contact_repair_calls=len(repairs),contact_repairs=repairs,
            contact_repair_supervision=1000*auxiliary/max(1,len(repairs)),
            inertial_forecast_is_target_only=True)
    if metric_ray_scales:
        diagnostic['contact_metric_ray_scales']=metric_ray_scales
    if separate_ray_scales:diagnostic['separate_subspace_ray_scales']=separate_ray_scales
    if activation_ray_scales:
        diagnostic['contact_activation_ray_scales']=activation_ray_scales
    if hasattr(context,'motion_step_caps'):
        diagnostic['contact_motion_ray_scales']=context.motion_step_caps
        diagnostic['contact_motion_domain_valid']=bool(context.motion_step_valid.all())
    contact_counts = {}
    if hasattr(context.contacts,'source_kind'):
        particle_shape=context.contacts.source_kind==1
        contact_counts['particle_shape_candidate_rows']=particle_shape.sum()
        contact_counts['active_particle_shape_rows']=(updated['active']&particle_shape[None]).sum()
        # Count reciprocal mobile particle/body rows separately from ground.
        owners=context.contacts.owners
        eligible=owners>=0
        if hasattr(context.contacts,'soft'):
            soft=context.contacts.soft.ports
            soft_begin=context.contacts.rigid_count
            eligible=eligible.clone()
            eligible[soft_begin:soft_begin+len(soft.owners)]&=(soft.weights>0).any(1)
        mobile=scene.movable[owners.clamp_min(0)]&eligible
        particles=scene.metadata.get('particle_count',0)
        bodies=scene.metadata.get('body_count',0)
        mobile_particle=(mobile&(owners<particles)).any(-1)
        mobile_body=(mobile&(owners>=particles)&(owners<particles+bodies)).any(-1)
        coupled=particle_shape&mobile_particle&mobile_body
        contact_counts['active_dynamic_particle_body_rows']=(updated['active']&coupled[None]).sum()
    if hasattr(context,'anticipated_contacts'):diagnostic['anticipated_contact_metric_rows']=context.anticipated_contacts
    feature_counts = {}
    if hasattr(context.contacts,'soft_feature_size'):
        feature_counts={str(size):(updated['active']&(context.contacts.soft_feature_size==size)[None]).sum()
                        for size in (1,2,3)}
    if contact_counts or feature_counts:
        counts = torch.stack((*contact_counts.values(), *feature_counts.values())).tolist()
        diagnostic.update(zip(contact_counts, counts))
        if feature_counts:
            diagnostic['active_soft_feature_rows']=dict(zip(feature_counts, counts[len(contact_counts):]))
    if physics is not None and hasattr(physics,'contact_safety'):diagnostic['contact_safety']=physics.contact_safety
    if physics is not None and hasattr(physics,'diagnostics'):diagnostic.update(physics.diagnostics(scene,updated))
    if hasattr(context,'geometric_step_caps'):
        diagnostic['geometric_step_caps']=context.geometric_step_caps
        diagnostic['geometric_step_domain_valid']=bool(context.geometric_step_valid.all())
    if allow_stall:diagnostic['internal_stalls_allowed_with_final_selection_required']=True
    if retain_accepted:
        diagnostic['internal_stalls_allowed_with_final_selection_required']=False
        diagnostic['accepted_primal_iterate_required_for_each_entity']=True
        diagnostic['retained_accepted_iterate_entities']=(progressed&~selected&scene.movable[None]).detach()
    if getattr(scene,'request_physical_load_packets',False):
        from .physical_loads import packets_from_rows
        diagnostic['physical_load_packets']=packets_from_rows(scene,context.contacts,updated,start.x) if bool(valid.all()) else None
    if getattr(scene,'request_contact_wrench',False):
        # This is the already evaluated last physical row, before its
        # tangent multiplier is advanced. Re-evaluation would add a dual step.
        if len(context.contacts.owners) and ('force' not in updated or 'torque' not in updated):
            raise NotImplementedError('Weighted/mixed physical loads require real-owner packets')
        empty=current.x.new_zeros(len(start.x),0,2,3)
        diagnostic['contact_wrench']=torch.cat((updated.get('force',empty),updated.get('torque',empty)),-1).detach()
    return output,diagnostic
