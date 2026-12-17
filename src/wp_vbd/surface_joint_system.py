import os
"""One elastic, weighted-contact and finite-joint protected response."""
import math
from types import SimpleNamespace

import torch

from . import general_joint_system as joints, mixed_contact_system as pins
from . import rigid_contact_system as rigid, surface_contact_rows as surface
from .data import State
from .mixed_metric import FrozenMixedMetric
from .mixed_physics import residual_system, incremental_objective
from .mixed_solver import relation_inputs
from .unified_graph import build_topology, static_component_labels
from . import prescribed_motion as prescribed

supports_rigid_component_batch = False
contact_safety = 'BOUNDED_ENTITY_MOTION_AND_MATERIAL_ORIENTATION; FINITE_CONTACT_PENETRATION; NO_GENERAL_SURFACE_CCD_GUARANTEE'
HISTORY_KEYS = pins.HISTORY_KEYS | {'joint_angle_prev'}


def _tangent_history_enabled(scene):
    return bool(scene.metadata.get('surface_tangent_memory',False))
coarse = rigid.coarse
path_feasible = pins.path_feasible


def pin_state(state):
    return State(state.x, state.q, state.v, state.omega, {key: state.history[key] for key in pins.HISTORY_KEYS})


def validate_history(scene, start):
    # The native entry point, chart construction and predictor validate the
    # same history tensors. Reuse a successful check while their versions and
    # the immutable layout agree. Unversioned tensors still get checked.
    history = start.history
    validate_once = (start.x.is_cuda and not torch.is_grad_enabled() and history is not None
                     and getattr(scene, 'resident_static_structure', False)
                     and not prescribed.enabled(scene))
    if validate_once:
        from .static_topology import tensor_versions
        fields = tuple(sorted(history))
        tensors = tuple(history[key] for key in fields)
        versions = tensor_versions(tensors)
        layout = (len(start.x), len(scene.fixed_particle_ids), len(scene.joint_spec.owners),
                  scene.metadata.get('persistent_rigid_friction', False),
                  scene.metadata.get('rigid_tangent_history_capacity', 8192),
                  _tangent_history_enabled(scene), scene.metadata.get('surface_tangent_history_capacity'))
        cached = getattr(scene, '_validated_surface_history', None)
        if versions is not None and cached is not None and cached[:3] == (fields, versions, layout):
            return
    else:
        versions = None
    expected=HISTORY_KEYS | (prescribed.HISTORY_KEYS if prescribed.enabled(scene) else set())
    if scene.metadata.get('persistent_rigid_friction',False):
        from .rigid_tangent_memory import HISTORY_KEYS as rigid_keys, ensure_history
        if start.history is None:raise ValueError('Physical history required for rigid friction memory')
        ensure_history(start,scene.metadata.get('rigid_tangent_history_capacity',8192))
        expected |= rigid_keys
    if _tangent_history_enabled(scene):
        from .surface_tangent_memory import HISTORY_KEYS as tangent_keys
        expected |= tangent_keys
        if start.history is None:
            raise ValueError('Complete accepted pin and joint-angle history required')
        missing=tangent_keys-set(start.history)
        if missing:
            if missing != tangent_keys:
                raise ValueError('Partial surface tangent history is not admissible')
            from .surface_tangent_memory import initial_history
            start.history.update(initial_history(start,scene.metadata['surface_tangent_history_capacity']))
    if start.history is None or set(start.history) != expected:
        raise ValueError('Complete accepted pin and joint-angle history required')
    pins.validate_history(scene, pin_state(start))
    angle = start.history['joint_angle_prev']
    if angle.shape != (len(start.x), len(scene.joint_spec.owners)) or not bool(torch.isfinite(angle).all()):
        raise ValueError('Invalid joint winding history')
    if prescribed.enabled(scene):prescribed.previous(scene,start)
    if versions is not None and len(history) == len(fields):
        scene._validated_surface_history = fields, versions, layout, tensors


def inverse_mass(scene, state):
    from . import math3d as so3
    value = state.x.new_zeros(len(state.x), scene.n, 6, 6)
    mass = torch.where(scene.movable, scene.mass.clamp_min(1e-30).reciprocal(), 0.)
    value[..., :3, :3] = mass[None, :, None, None]*torch.eye(3, device=scene.device, dtype=state.x.dtype)
    rotation = so3.matrix(state.q)
    _ang = rotation@scene.inverse_inertia@rotation.transpose(-1, -2)
    value[..., 3:, 3:] = 0.5*(_ang + _ang.transpose(-1, -2))
    return value*scene.dof[None, :, :, None]*scene.dof[None, :, None, :]


def _positive_native_inertias(scene):
    """Certify the static blocks used to construct the physical inverse."""
    from . import math3d as so3
    from .static_topology import tensor_versions
    if torch.is_grad_enabled() or not getattr(scene, 'fast_inference_assembly', False):
        return False
    local = scene.inverse_inertia
    version = tensor_versions((local,))
    if version is None:
        return False
    cached = getattr(scene, '_certified_native_inertias', None)
    if cached is not None and cached[0] == version:
        return cached[1]
    if not bool(torch.isfinite(local).all() & (local == local.transpose(-1, -2)).all()):
        result = False
    else:
        values, _ = so3.eigh_zero_safe(local)
        largest = values[..., -1]
        # For nonzero angular blocks, keep a margin larger than floating
        # point error. Rotations and the subsequent DOF mask preserve PSD.
        zero = (local == 0.).all(dim=(-1, -2))
        result = bool((zero | ((largest > 0.) & (values[..., 0] >= 1e-8*largest))).all())
    scene._certified_native_inertias = (version, result, local)
    return result


def begin(scene, start, candidates, dt, *, material_start_override=None):
    validate_history(scene, start)
    ids = scene.fixed_particle_ids
    if len(ids):
        previous = torch.where(start.history['pin_initialized'][:, None, None], start.history['pin_x_prev'], start.x[:, ids])
        material_x = start.x.index_copy(1, ids, previous)
        pin_velocity = (start.x[:, ids] - previous) / dt
    else:
        material_x = start.x
        pin_velocity = start.x[:, :0]
    material_start = State(material_x, start.q, start.v, start.omega)
    if prescribed.enabled(scene):
        material_start.history=start.history
        material_start=prescribed.previous(scene,material_start)
    if material_start_override is not None:
        if material_start_override.x.shape!=start.x.shape or material_start_override.q.shape!=start.q.shape:
            raise ValueError('Complete shared material-start pose layout required')
        material_start=material_start_override
    candidates.soft.ports.compiled_response_kernels=bool(getattr(scene,'compiled_response_kernels',False))
    from .stiffness_aware_delassus import auto_enabled as _auto_schur, effective_inverse_mass as _eff_inv, scene_topology_features as _schur_topo
    _schur_inv = None; _schur_t = None
    _prev_ang = start.history['joint_angle_prev']
    _jstart = scene.joint_coordinates(material_start, _prev_ang)
    _tgts, _trates, _effs = scene.joint_controls
    if _auto_schur():
        _jctx = None
        if os.environ.get('WP_VBD_SCHUR_INCLUDE_JOINTS', '1') not in ('0', 'false', 'False'):
            _jctx = SimpleNamespace(previous_angle=_prev_ang, joint_start=_jstart, dt=dt,
                                    targets=_tgts, target_rates=_trates, efforts=_effs)
        _schur_inv = _eff_inv(scene, start, material_start, dt, joint_context=_jctx); _schur_t = _schur_topo(scene)
    rc = rigid.begin(scene, start, candidates.rigid, dt, tangent_inverse_mass_blocks=_schur_inv); rc.material_start = material_start
    if scene.metadata.get('persistent_rigid_friction',False):
        from .rigid_tangent_memory import HISTORY_KEYS as rigid_keys, match_force
        rc.accepted_tangent_history={key:start.history[key] for key in rigid_keys}
        depth=candidates.rigid.geometry(scene,start)[-1]
        alpha=scene.metadata['contact_alpha']
        effective=torch.where(depth<0,depth,(1-alpha)*depth)
        load=candidates.rigid.material[None]*effective.clamp_min(0)
        rc.dual_t=match_force(candidates.rigid,rc.accepted_tangent_history,load,candidates.rigid.mu)
    tangent_scale = scene.metadata.get('soft_tangent_support_scale', 1.)
    static_tangent_scale = scene.metadata.get('static_soft_tangent_support_scale')
    free_tangent_scale = scene.metadata.get('free_soft_tangent_support_scale')
    if static_tangent_scale is not None or free_tangent_scale is not None:
        owner = candidates.soft.ports.ids[:, 0]
        body_moves = scene.movable[owner]
        tangent_scale = start.x.new_tensor(tangent_scale)
        if free_tangent_scale is not None:
            from .actuated_response import actuated_nodes

            free = body_moves & ~actuated_nodes(scene)[owner]
            tangent_scale = torch.where(free, start.x.new_tensor(free_tangent_scale), tangent_scale)
        if static_tangent_scale is not None:
            tangent_scale = torch.where(body_moves, tangent_scale, start.x.new_tensor(static_tangent_scale))
    sc = surface.begin(candidates.soft, start, scene.body_com, inverse_mass(scene, start), dt,
                       candidates.soft_material, scene.metadata['friction_epsilon'], material_start=material_start,
                       tangent_support_scale=tangent_scale, tangent_inverse_mass_blocks=_schur_inv, schur_topology=_schur_t,
                       closed_form_tangent=scene.metadata.get('closed_form_surface_tangent_support',False),
                       _certified_positive_blocks=_positive_native_inertias(scene),
                       static_world_support=scene.metadata.get('static_world_contact_compliance', False),
                       contact_phase_damping=getattr(scene, 'residual_surface_contact_phase_damping', False),
                       normal_transition_m=getattr(scene, 'residual_surface_normal_transition_m', 0.),
                       overlap_onset_m=scene.metadata.get('residual_surface_overlap_onset_m'),
                       overlap_owner=scene.metadata.get('residual_surface_overlap_owner'),
                       overlap_gain=scene.metadata.get('residual_surface_overlap_gain', surface.OVERLAP_STABILIZATION_GAIN),
                       trace_friction=scene.metadata.get('trace_residual_branches', False))
    context = SimpleNamespace(contacts=candidates, rigid=rc, soft=sc, material_start=material_start,
                              pin_velocity=pin_velocity, dt=dt,
                              rho_t=torch.cat((rc.rho_t, sc.rho_t), 1),
                              dual_t=torch.cat((rc.dual_t, sc.dual_t), 1),
                              previous_angle=start.history['joint_angle_prev'])
    sc.compiled_rows=bool(getattr(scene,'compiled_contact_rows',False))
    context.joint_start = scene.joint_coordinates(material_start, context.previous_angle)
    context.targets, context.target_rates, context.efforts = scene.joint_controls
    if _tangent_history_enabled(scene):
        from .surface_tangent_memory import HISTORY_KEYS as tangent_keys, match_force
        context.surface_tangent_history={key:start.history[key] for key in tangent_keys}
        capacity = context.surface_tangent_history['surface_contact_shape'].shape[1]
        active_only = scene.metadata.get('compact_surface_tangent_history', False)
        if not active_only and capacity < len(candidates.soft.shape):
            raise ValueError(f'{len(candidates.soft.shape)} surface contact rows exceed tangent-history capacity {capacity}')
        depth=candidates.soft.geometry(start,scene.body_com,jacobian=False)[-1]
        normal_load=surface.normal_load(candidates.soft,start,scene.body_com,sc,depth)
        force_eligible = None
        if (scene.metadata.get('surface_tangent_witness_transport', False)
                and candidates.soft.mesh_force_filter is not None):
            # Keep the accepted tangent available across a feature handoff.
            # The current row's ownership and Coulomb load still gate its force and merit.
            force_eligible = normal_load > 0
            normal_load = surface.normal_load(candidates.soft, start, scene.body_com, sc, depth, eligible=True)
        sc.dual_t=match_force(candidates.soft,context.surface_tangent_history,
                              normal_load,candidates.soft_material.friction,
                              gpu_search=scene.metadata.get('surface_tangent_gpu_search', False),
                              cpu_search=scene.metadata.get('surface_tangent_cpu_search', False),
                              active_only=active_only, force_eligible=force_eligible)
        context.dual_t=torch.cat((rc.dual_t,sc.dual_t),1)
    return context


def rows(scene, state, start, context, *, terminal=False):
    c = context.contacts; count = c.rigid_count
    context.rigid.dual_t = context.dual_t[:, :count]
    context.soft.dual_t = context.dual_t[:, count:]
    rr = rigid.rows(scene, state, start, context.rigid, terminal=terminal)
    sr = surface.rows(c.soft, state, scene.body_com, context.soft, terminal=terminal,
                      live_jacobian=getattr(scene,'residual_live_surface_port_jacobian',False),
                      live_metric=getattr(scene,'residual_live_surface_row_metric',False))
    if terminal:
        coordinates = scene.joint_coordinates(state,context.previous_angle,jacobian=False)
        spec = scene.joint_spec
        enabled = spec.enabled
        if scene.metadata.get('prescribed_pose_history'):
            enabled = enabled & scene.movable[spec.owners].any(-1)
        joint_valid = (coordinates.valid & context.joint_start.valid) | ~enabled
        context.final_joint_axis = coordinates.axis
        return dict(active=torch.cat((rr['active'],sr['active']),1),
                    raw_depth=torch.cat((rr['raw_depth'],sr['raw_depth']),1),
                    tangent_force=torch.cat((rr['tangent_force'],sr['tangent_force']),1),
                    valid=torch.cat((rr['valid'],sr['valid'],joint_valid),1),
                    rigid_rows=rr,soft_rows=sr)
    jr = joints.joint_rows(scene, state, context)
    ids = scene.joint_spec.owners
    residual = rr['residual']+sr['residual']
    residual = residual.index_add(1, ids.flatten(), jr['pair_residual'].flatten(1, 2))*scene.dof
    from .linearization_mode import force_only
    terms = [] if force_only() else [*rr['terms'], sr['metric_term'], joints.joint_metric_term(scene, jr)]
    return {'residual': residual, 'terms': terms,
            'active': torch.cat((rr['active'], sr['active']), 1),
            'raw_depth': torch.cat((rr['raw_depth'], sr['raw_depth']), 1),
            'tangent_force': torch.cat((rr['tangent_force'], sr['tangent_force']), 1),
            'valid': torch.cat((rr['valid'], sr['valid'], jr['valid']), 1),
            'rigid_rows': rr, 'soft_rows': sr, 'joint_rows': jr}


def system(scene, state, start, tx, tq, context):
    residual, _, extras, base = residual_system(scene, state, context.material_start, tx, tq, context.dt, return_metric_base=True)
    jacobian = None
    if not (getattr(scene, 'fast_inference_assembly', False) or getattr(scene, 'residual_optimizer_inference', False)):
        jacobian, _ = relation_inputs(scene.elastic_scene, state, context.material_start, extras, context.dt, torch.ones_like(state.x[..., 0]))
    elastic = FrozenMixedMetric(scene, state, context.material_start, tx, tq, context.dt, extras, jacobian, base=base, elastic_mode='objective')
    result = rows(scene, state, start, context)
    result['elastic_extras'] = extras
    result['topology_active'] = result['active']
    anticipated = []
    if getattr(scene, 'predictive_contact_metric', False):
        from .surface_contact_anticipation import metric as prepare
        joint_term = result['terms'][-1]
        base_metric = rigid.ContactMetric(elastic.local, [*elastic.terms, joint_term], scene.dof,
            compiled_response_kernels=bool(getattr(scene,'compiled_response_kernels',False)))
        joint_residual = state.x.new_zeros(*state.x.shape[:2], 6).index_add(1, scene.joint_spec.owners.flatten(), result['joint_rows']['pair_residual'].flatten(1, 2))*scene.dof
        force_aware=bool(scene.metadata.get('force_aware_material_anticipation',False))
        anticipation_residual=residual+result['residual'] if force_aware else residual+joint_residual
        anticipated, topology, valid = prepare(scene, state, State(tx, tq, start.v, start.omega), base_metric, context.contacts, result, anticipation_residual,
                                               force_aware_material=force_aware,dt=context.dt)
        result['topology_active'] = topology; result['valid'] = torch.cat((result['valid'], valid[:, None]), -1)
        context.anticipated_contacts = int((topology & ~result['active']).sum())
    metric = rigid.ContactMetric(elastic.local, [*elastic.terms, *result['terms'], *anticipated], scene.dof,
        compiled_response_kernels=bool(getattr(scene,'compiled_response_kernels',False)))
    return (residual+result['residual'])*scene.dof, metric, result


def merit(scene, state, start, tx, tq, context, frozen):
    if (getattr(scene,'compiled_candidate_kernels',False)
            and not torch.is_grad_enabled() and state.x.is_cuda):
        # Preserve the port domain checks, but perform them once at the
        # boundary of the fused material/contact energy calculation.
        context.contacts.soft.ports._validate_state(state,scene.body_com)
        joint=(joints.joint_energy(scene,state,context,frozen_bound=frozen['joint_rows']['bound_lower'])
               if len(scene.joint_spec.owners) else None)
        from .compiled_contact import evaluate as compiled
        return compiled(_candidate_merit_tensor,scene,state,start,tx,tq,context,frozen,joint)
    return _eager_merit(scene, state, start, tx, tq, context, frozen)


def prepare_line_search_merit(scene, start, tx, tq, context, frozen):
    """Freeze geometry and force coefficients shared by all rays in this search."""
    rigid_merit = rigid.prepare_merit(scene, start, tx, tq, context.rigid, frozen['rigid_rows'])
    soft_coefficients = surface.prepare_merit(context.soft, frozen['soft_rows'])
    return lambda state: _eager_merit(scene, state, start, tx, tq, context, frozen,
                                      rigid_merit=rigid_merit, soft_coefficients=soft_coefficients)


def _eager_merit(scene, state, start, tx, tq, context, frozen, *, rigid_merit=None, soft_coefficients=None):
    empty = state.x.new_empty(len(state.x), 0)
    energy = incremental_objective(scene, state, context.material_start, tx, tq, context.dt, empty)
    rigid_energy = (rigid.merit(scene, state, start, tx, tq, context.rigid, frozen['rigid_rows'], include_inertia=False)
                    if rigid_merit is None else rigid_merit(state))
    energy = energy + rigid_energy
    soft = context.contacts.soft
    pair = surface.merit(soft, state, scene.body_com, context.soft, frozen['soft_rows'], prepared=soft_coefficients)
    energy=_add_soft_merit(scene,soft,energy,pair)
    if not len(scene.joint_spec.owners):return energy
    joint = joints.joint_energy(scene, state, context, frozen_bound=frozen['joint_rows']['bound_lower'])
    return _add_joint_merit(scene,energy,joint)


def _add_soft_merit(scene,soft,energy,pair):
    ids=soft.ports.ids
    mobile = scene.movable[ids] & (soft.ports.owners >= 0) & (soft.ports.weights > 0).any(1)
    count = mobile.sum(-1).clamp_min(1)
    for slot in range(ids.shape[1]):
        # Bool/integer division otherwise produces FP32 fractions: three
        # owners then allocate 1.0000000298 times the FP64 contact energy.
        share = mobile[:, slot].to(energy.dtype)/count
        energy = energy.index_add(1, ids[:, slot], pair*share[None])
    return energy


def _add_joint_merit(scene,energy,joint):
    ids = scene.joint_spec.owners; mobile = scene.movable[ids]; count = mobile.sum(-1).clamp_min(1)
    for side in (0, 1): energy = energy.index_add(1, ids[:, side], joint*(mobile[:, side]/count)[None])
    return energy


def _candidate_merit_tensor(scene,state,start,tx,tq,context,frozen,joint):
    """Same energy and owner distribution, with validated pure geometry."""
    empty=state.x.new_empty(len(state.x),0)
    energy=incremental_objective(scene,state,context.material_start,tx,tq,context.dt,empty)
    energy=energy+rigid._merit(scene,state,start,tx,tq,context.rigid,frozen['rigid_rows'],
                              include_inertia=False,tensor_geometry=True)
    soft=context.contacts.soft
    pair=surface._merit_tensor(soft,state,scene.body_com,context.soft,frozen['soft_rows'])
    energy=_add_soft_merit(scene,soft,energy,pair)
    return energy if joint is None else _add_joint_merit(scene,energy,joint)


def relation_features(scene, state, start, context, result, feedback):
    _, structural = relation_inputs(scene.elastic_scene, state, context.material_start, result['elastic_extras'], context.dt, feedback,
                                    features_only=getattr(scene, 'residual_optimizer_inference', False))
    contact = rigid.relation_features(scene, state, start, context.rigid, result['rigid_rows'], feedback)
    c = context.contacts.soft; r = result['soft_rows']; ctx = context.soft
    b = len(state.x); count = len(c.shape); dt = context.dt; length = scene.length
    value = state.x.new_zeros(b, count, 9); parameter = torch.zeros_like(value); rate = torch.zeros_like(value)
    displacement = r['point'][:, :, 1]-ctx.start_point[:, :, 1]-r['point'][:, :, 0]+ctx.start_point[:, :, 0]+ctx.surface_velocity*dt
    tangent = -(displacement-(displacement*c.normal).sum(-1, keepdim=True)*c.normal)+ctx.c0_t
    mass = (scene.mass[c.ports.ids][:, None]*c.ports.weights).sum((-1, -2))
    value[..., 0] = r['raw_depth']/length; value[..., 1:4] = tangent/length
    value[..., 4] = r['normal_load']*dt**2/(mass[None].clamp_min(1e-30)*length)
    value[..., 5:8] = c.ports.weights[None, :, 1, 1:]
    value[..., 8] = c.feature_size/3
    parameter[..., 0] = torch.log1p(ctx.material.stiffness*length**2)/10
    parameter[..., 1] = torch.log1p(ctx.material.damping*length**2/dt)/10
    parameter[..., 2] = ctx.material.friction
    parameter[..., 3] = (c.radius+c.shape_margin)/length
    parameter[..., 4] = scene.metadata['friction_epsilon']*dt/length
    parameter[..., 5] = c.ports.weights[:, 1, 1:].square().sum(-1)
    velocity = torch.cat((state.v, state.omega), -1)
    speed = torch.einsum('brpsci,brsi->brpc', r['jacobian'], velocity[:, c.ports.ids])
    rate[..., 0] = ((speed[:, :, 1]-speed[:, :, 0])*c.normal).sum(-1)*dt/length
    feed = feedback[:, c.ports.ids[:, 0]]
    activity = r['active'].to(value.dtype)
    if getattr(scene, 'residual_smooth_surface_message_activation', False):
        activity = r.get('smooth_neural_activity', activity)
    scalar = torch.stack((activity, value.new_full((b, count), math.log(dt)), torch.log1p(mass)[None].expand(b, -1), feed, torch.ones_like(feed)), -1)
    soft = torch.cat((value, parameter, rate, scalar), -1)
    proxy = SimpleNamespace(**{**vars(context), **vars(context.rigid)})
    proxy.previous_angle=context.previous_angle; proxy.joint_start=context.joint_start
    proxy.targets=context.targets; proxy.target_rates=context.target_rates; proxy.efforts=context.efforts
    joint = joints.relation_features(scene, state, start, proxy, {**result['rigid_rows'], 'joint_rows':result['joint_rows']}, feedback)[:, context.contacts.rigid_count:]
    return torch.cat((structural, contact, soft, joint), 1)


def acceptance_groups(scene, candidates, depth, travel, *, labels=False, metric_active=None):
    owners = candidates.owners
    motion = (travel[0, owners.clamp_min(0)]*(owners >= 0)).sum(-1)
    active = (depth[0]+motion >= 0) & (candidates.material > 0)
    if metric_active is not None: active = active | metric_active[0]
    if getattr(scene,'fast_inference_assembly',False) and not torch.is_grad_enabled():
        fixed_groups = _single_structural_group(scene)
        if fixed_groups is not None:
            return fixed_groups[0] if labels else fixed_groups[1]
    incidence, kinds, enabled = scene.all_relations(owners, active)
    fast=bool(getattr(scene,'fused_physical_checks',False))
    graph = build_topology(scene.kind, scene.movable, scene.object_id, incidence, kinds, potential_active=enabled,
                           make_slots=False, fused_host=fast, structural_prefix=len(scene.structural_incidence),
                           structural_labels=static_component_labels(scene))
    if labels: return graph.interaction_id
    return [torch.where(graph.interaction_id == key)[0] for key in torch.unique(graph.interaction_id).tolist() if bool(scene.movable[graph.interaction_id == key].any())]


def _single_structural_group(scene):
    """Reuse membership when structural rows already connect every movable node."""
    from .static_topology import tensor_versions

    tensors = (scene.kind, scene.movable, scene.object_id, scene.structural_incidence, scene.structural_kind)
    version = tensor_versions(tensors)
    if version is None:
        return None
    cached = getattr(scene, '_structural_acceptance_group', None)
    if cached is not None and cached[0] == version:
        return cached[1]
    structural = build_topology(*tensors, make_slots=False, fused_host=scene.device.type=='cuda')
    ids = torch.where(scene.movable)[0]
    result = None
    if len(ids) and bool((structural.interaction_id[ids] == structural.interaction_id[ids[0]]).all()):
        # Static owners never join components. Additional contact rows cannot
        # change either the sole movable component or its representative.
        result = (structural.interaction_id, [ids])
    scene._structural_acceptance_group = (version, result, tensors)
    return result


def predictor_domain(scene, start, forecast, config, *, dt=None):
    validate_history(scene, start)
    return pins.predictor_domain(scene, pin_state(start), forecast, config, dt=dt) & joints.predictor_domain(scene, start, forecast, config, dt=dt)


def tangent(scene, state): return joints.tangent(scene, state)
def retract(scene, state): return joints.retract(scene, state)
def valid_state(scene, state): return pins.valid_state(scene, state) & joints.valid_state(scene, state)


def diagnostics(scene, result):
    if not scene.metadata.get('record_grasp_forces'):return {}
    contact=scene.candidates.soft;value=result['soft_rows']
    dynamic=contact.ports.owners[:,0]<scene.world
    ids=torch.where(dynamic)[0]
    tangent=value['tangent_force'][:,ids];load=value['normal_load'][:,ids]
    limit=scene.candidates.soft_material.friction[ids]*load
    ratio=tangent.norm(dim=-1)/limit.clamp_min(1e-30)
    maximum=ratio.max() if ratio.numel() else ratio.new_zeros(())
    batches=torch.cat((tangent.sum(1),load.sum(-1,keepdim=True),limit.sum(-1,keepdim=True),
                       maximum.expand(len(load),1)),-1).detach().tolist()
    diagnostic = {'dynamic_soft_tangent_force_world':[row[:3] for row in batches],
                  'dynamic_soft_normal_load_sum':[row[3] for row in batches],
                  'dynamic_soft_coulomb_capacity_sum':[row[4] for row in batches],
                  'maximum_dynamic_soft_coulomb_ratio':batches[0][5] if batches else 0.,
                  'soft_tangent_support_scale':scene.metadata.get('soft_tangent_support_scale',1.)}
    measured_owners = getattr(scene, 'soft_force_diagnostic_owners', None)
    if measured_owners is not None:
        force = value['force'][:, :, 1]
        normal = value['normal_load']
        capacity = scene.candidates.soft_material.friction * normal
        quantities = torch.cat((force, value['tangent_force'], normal[..., None], capacity[..., None]), -1)
        owner_mask = contact.ports.owners[:, :1] == measured_owners[None]
        diagnostic['measured_soft_owner_forces'] = (owner_mask.T.to(force) @ quantities).detach().tolist()
    return diagnostic


def finish(scene, start, output, context, accepted):
    output = pins.finish(scene, pin_state(start), output, context, accepted)
    axis = getattr(context, 'final_joint_axis', None)
    if axis is None:
        axis = scene.joint_coordinates(output, context.previous_angle).axis
    value = axis[..., 3]
    angle = torch.where(scene.joint_spec.angular_mode == 1, value, 0.)
    history = {**output.history, 'joint_angle_prev':torch.where(accepted[:, None], angle, context.previous_angle)}
    if scene.metadata.get('persistent_rigid_friction',False):
        from .rigid_tangent_memory import commit
        history.update(commit(context.contacts.rigid,context.dual_t[:,:context.contacts.rigid_count],
                              accepted,context.rigid.accepted_tangent_history,
                              differentiable=scene.metadata.get('differentiate_rigid_friction_history',False)))
    if _tangent_history_enabled(scene):
        from .surface_tangent_memory import commit
        # The parent owns the terminal forces. The child still holds the
        # duals used while evaluating those forces.
        first=context.contacts.rigid_count
        final_tangent=context.dual_t[:,first:first+len(context.contacts.soft.shape)]
        history.update(commit(context.contacts.soft, final_tangent, accepted, context.surface_tangent_history,
                              active_only=scene.metadata.get('compact_surface_tangent_history', False),
                              differentiable=getattr(context, 'differentiate_surface_friction_history', False)))
    velocity,omega=output.v,output.omega
    if prescribed.enabled(scene):
        history,velocity,omega=prescribed.commit(scene,start,output,context,accepted,history,velocity,omega)
    return State(output.x, output.q, velocity, omega, history)
