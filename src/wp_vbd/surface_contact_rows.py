"""Prototype finite contact rows pulled back through weighted point ports.

No solver route, collision lifetime, path guard or mixed-joint admission is
provided here. Native mesh packets require an owned geometric force filter.
"""
from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import NamedTuple

import torch

from . import math3d as so3
from .rigid_contact_rows import ContactContext, evaluate, friction_potential, normal_transition as _normal_transition
from .native_array import native_tensor

OVERLAP_STABILIZATION_GAIN = 4.


@dataclass
class SurfaceMaterial:
    stiffness: torch.Tensor
    damping: torch.Tensor
    friction: torch.Tensor


def export_material(model, snapshot, wp, newton):
    allowed = [int(getattr(newton.GeoType, name)) for name in
               ('PLANE', 'SPHERE', 'BOX', 'CAPSULE', 'CYLINDER', 'CONE', 'ELLIPSOID')]
    kind = native_tensor(wp, model.shape_type)[snapshot.shape].long()
    mesh = torch.isin(kind, kind.new_tensor([int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH)]))
    analytic = torch.isin(kind, kind.new_tensor(allowed))
    needs_filter = mesh.any() | (snapshot.rigid_primitive >= 0).any()
    def shape(name): return native_tensor(wp, getattr(model, name))[snapshot.shape].double()
    ke = .5*(shape('shape_material_ke')+model.soft_contact_ke)
    kd = .5*(shape('shape_material_kd')+model.soft_contact_kd)
    mu_shape = shape('shape_material_mu'); mu_soft = ke.new_tensor(model.soft_contact_mu)
    supported, valid_material = torch.stack((
        (analytic | mesh).all() & (~needs_filter | (snapshot.mesh_force_filter is not None)),
        torch.stack([(torch.isfinite(value) & (value >= 0)).all()
                     for value in (ke, kd, mu_shape, mu_soft)]).all(),
    )).tolist()
    if not supported:
        raise ValueError('Mesh primitive force eligibility requires its separate filter')
    if not valid_material:
        raise ValueError('Invalid finite surface contact material')
    return SurfaceMaterial(ke, kd, (mu_shape*mu_soft).sqrt())


def _surface_mobility(snapshot, state, body_com, inverse, *, static_world_support):
    ports = snapshot.ports
    eligible = (static_world_support and not torch.is_grad_enabled() and state.x.device.type == 'cpu'
                and ports.surface_layout and not ports.has_repeated_owners and len(state.x) == 1)
    world = ports.node_count - 1
    fixed = ports.owners[:, 0] == world if eligible else None
    if fixed is None or not bool(fixed.any()) or bool((inverse[:, world] != 0.).any()):
        point, jacobian, _ = snapshot.geometry(state, body_com)
        relative = ports.relative_jacobian(jacobian)
        return point, torch.einsum('brsci,brsij,brsdj->brcd', relative, inverse[:, ports.ids], relative)

    # A fixed world endpoint contributes zero mobility. The remaining
    # three point slots have scalar Cartesian weights and no spin columns.
    point, _, _ = snapshot.geometry(state, body_com, jacobian=False)
    _, lever = ports._surface_points(state, body_com)
    weight = ports.weights[:, 1, 1:].to(state.x)
    diagonal = inverse[:, ports.ids[:, 1:], :3, :3]
    left_weight = weight[None, :, :, None, None]
    material = ((diagonal * left_weight) * left_weight).sum(2)
    mobile = torch.where(~fixed)[0]
    if len(mobile):
        from .response_operator import skew

        identity = torch.eye(3, dtype=state.x.dtype, device=state.x.device)
        rotation = torch.cat((-identity.expand(*lever[:, mobile].shape[:-1], 3, 3), skew(lever[:, mobile])), -1)
        body = inverse[:, ports.ids[mobile, 0]]
        additional = (rotation @ body) @ rotation.transpose(-1, -2)
        material = material.index_add(1, mobile, additional)
    return point, material


def begin(snapshot, start, body_com, inverse_mass_blocks, dt, material, friction_epsilon, *,
          material_start=None, tangent_support_scale=1., closed_form_tangent=False,
          _certified_positive_blocks=False, static_world_support=False, contact_phase_damping=False,
          normal_transition_m=0., overlap_onset_m=None, overlap_owner=None, overlap_gain=OVERLAP_STABILIZATION_GAIN,
          trace_friction=False, tangent_inverse_mass_blocks=None, schur_topology=None):
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(friction_epsilon) or friction_epsilon < 0:
        raise ValueError('Positive dt and finite friction regularization required')
    if not math.isfinite(normal_transition_m) or normal_transition_m < 0 or (normal_transition_m and not contact_phase_damping):
        raise ValueError('A smooth surface normal transition requires a finite nonnegative width and contact-phase damping')
    if overlap_onset_m is not None and (not math.isfinite(overlap_onset_m) or overlap_onset_m <= 0 or overlap_owner is None
                                       or not math.isfinite(overlap_gain) or overlap_gain <= 0.):
        raise ValueError('Surface overlap stabilization requires a positive distance, gain and a receiving body')
    if isinstance(tangent_support_scale, torch.Tensor):
        if (tangent_support_scale.shape != snapshot.shape.shape
                or tangent_support_scale.device != start.x.device
                or not bool((torch.isfinite(tangent_support_scale) & (tangent_support_scale > 0)).all())):
            raise ValueError('One positive finite numerical tangential support scale per surface row required')
    elif not math.isfinite(tangent_support_scale) or tangent_support_scale<=0:
        raise ValueError('Finite positive numerical tangential support scale required')
    if inverse_mass_blocks.shape != (len(start.x), snapshot.ports.node_count, 6, 6):
        raise ValueError('Physical inverse mass/inertia blocks required')
    values = (material.stiffness, material.damping, material.friction)
    if any(value.shape != (len(snapshot.shape),) for value in values):
        raise ValueError('Finite nonnegative per-row contact material required')
    inverse = inverse_mass_blocks
    scale = inverse.abs().amax((-1, -2)).clamp_min(1.)
    valid_material, finite_inverse, asymmetric = torch.stack((
        torch.stack([(torch.isfinite(value) & (value >= 0)).all() for value in values]).all(),
        torch.isfinite(inverse).all(),
        ((inverse-inverse.transpose(-1, -2)).abs().amax((-1, -2)) > 1e-12*scale).any(),
    )).tolist()
    if not valid_material: raise ValueError('Finite nonnegative per-row contact material required')
    if not finite_inverse: raise ValueError('Nonfinite inverse mass')
    if asymmetric: raise ValueError('Inverse mass must be symmetric')
    if not _certified_positive_blocks:
        eigen, _ = so3.eigh_zero_safe(inverse)
        if bool((eigen < -1e-12*scale[..., None]).any()): raise ValueError('Inverse mass must be PSD')
    point, delassus = _surface_mobility(snapshot, start, body_com, inverse, static_world_support=static_world_support)
    normal = snapshot.normal
    normal_support = torch.einsum('rc,brcd,rd->br', normal, delassus, normal)
    if closed_form_tangent and not torch.is_grad_enabled():
        from .rigid_collision import largest_tangent_eigenvalue
        maximum = largest_tangent_eigenvalue(delassus, normal)
    else:
        outer = normal[:, :, None]*normal[:, None, :]
        projector = torch.eye(3, device=normal.device, dtype=normal.dtype)-outer
        tangent = projector[None]@delassus@projector[None]
        tangent_eigen, _ = so3.eigh_zero_safe(tangent)
        maximum = tangent_eigen[..., -1]
    rho_n = torch.where((normal_support > 0) & (material.stiffness[None] > 0), 1/(dt**2*normal_support.clamp_min(1e-30)), 0.)
    rho_t = torch.where(maximum > 0, 1/(dt**2*maximum.clamp_min(1e-30)), 0.)
    if tangent_inverse_mass_blocks is not None:
        from .stiffness_aware_delassus import schur_scale, apply_learned_residual
        from .rigid_collision import largest_tangent_eigenvalue
        _, dt_m = _surface_mobility(snapshot, start, body_com, tangent_inverse_mass_blocks, static_world_support=static_world_support)
        mt = largest_tangent_eigenvalue(dt_m, normal)
        rho_t_schur = torch.where(mt > 0, 1/(dt**2*mt.clamp_min(1e-30)), 0.) * schur_scale()
        rho_t = apply_learned_residual(rho_t_schur, rho_t, dt_m, normal, snapshot.ports.ids, schur_topology)
    else:
        rho_t = rho_t*tangent_support_scale
    delta = point[:, :, 1]-point[:, :, 0]
    c0 = -(delta-(delta*normal).sum(-1, keepdim=True)*normal)
    owner = snapshot.ports.ids[:, 0]
    velocity = so3.rotate(start.q[:, owner], snapshot.body_local_velocity[None])
    previous_point = point if material_start is None else snapshot.geometry(material_start, body_com,jacobian=False)[0]
    if contact_phase_damping:
        # For an initially separated pair, normal damping begins at entry
        # into the contact layer. Shift only the normal reference so the
        # same approach enters the force and every trial's merit.
        previous_separation = ((previous_point[:, :, 1] - previous_point[:, :, 0]) * normal).sum(-1)
        initial_gap = (previous_separation - snapshot.radius - snapshot.shape_margin).clamp_min(0.)
        previous_point = torch.stack((previous_point[:, :, 0],
                                      previous_point[:, :, 1] - initial_gap[..., None] * normal), dim=2)
    overlap = None
    if overlap_onset_m is not None:
        selected = (torch.isin(owner, owner.new_tensor(overlap_owner)) if isinstance(overlap_owner, tuple)
                    else owner == overlap_owner)
        overlap = (snapshot.shape_margin + overlap_onset_m, overlap_gain * material.stiffness * selected,
                   .25 * overlap_onset_m)
    return SimpleNamespace(start_point=previous_point, rho_n=rho_n, rho_t=rho_t, c0_t=c0,
                           dual_t=torch.zeros_like(delta), material=material, dt=dt,
                           friction_epsilon=friction_epsilon, surface_velocity=velocity,
                           contact_phase_damping=contact_phase_damping, normal_transition_m=normal_transition_m,
                           overlap_stabilization=overlap, trace_friction=trace_friction)


def _force_eligible(snapshot, state, body_com, depth):
    mesh_filter = getattr(snapshot, 'mesh_force_filter', None)
    if mesh_filter is None:
        return torch.ones_like(depth, dtype=torch.bool)
    return mesh_filter(state, body_com)


def _normal_depth(depth, width):
    if not width:
        return depth, None
    _, force_depth, curvature = _normal_transition(depth, width)
    return force_depth, curvature


def normal_load(snapshot, state, body_com, context, depth, *, eligible=None):
    """Use the same physical Coulomb load for rows and incoming friction memory."""
    if eligible is None:
        eligible = _force_eligible(snapshot, state, body_com, depth)
    force_depth, _ = _normal_depth(depth, getattr(context, 'normal_transition_m', 0.))
    return (context.material.stiffness[None] * eligible) * force_depth.clamp_min(0.)


def rows(snapshot, state, body_com, context, *, terminal=False, live_jacobian=False, live_metric=False):
    from .linearization_mode import force_only
    only_force=terminal or force_only()
    point, jacobian, depth = snapshot.geometry(state, body_com, jacobian=not terminal)
    if not len(snapshot.shape):
        empty_metric = point.new_zeros(*depth.shape, 3, 3)
        return {'force': torch.zeros_like(point), 'torque': torch.zeros_like(point),
                'residual': point.new_zeros(len(point), snapshot.ports.node_count, 6),
                'metric_term': None if only_force else snapshot.ports.metric_term(jacobian.detach(), empty_metric),
                'normal_solve_metric': empty_metric, 'tangent_solve_metric': empty_metric,
                'tangent_force': point[:, :, 0], 'valid': torch.ones_like(depth, dtype=torch.bool),
                'point': point, 'jacobian': jacobian, 'raw_depth': depth,
                'normal_load': depth, 'damping_active': depth, 'active': depth.bool()}
    material = context.material
    eligible = _force_eligible(snapshot, state, body_com, depth)
    stiffness = material.stiffness[None]*eligible
    damping_material = material.damping[None]*eligible
    normal = snapshot.normal
    displacement = point[:, :, 1]-context.start_point[:, :, 1]-point[:, :, 0]+context.start_point[:, :, 0]
    normal_displacement = (displacement*normal).sum(-1)
    width = getattr(context, 'normal_transition_m', 0.)
    force_depth, contact_curvature = _normal_depth(depth, width)
    normal_approach = None
    if width:
        _, damping_force, damping_curvature = _normal_transition(-normal_displacement, width)
        normal_approach = -damping_force / context.dt
    load = stiffness * force_depth.clamp_min(0)
    dual = (context.dual_t+load[..., None]*normal)*eligible[..., None]
    local = point.new_zeros(*point.shape[:-1], 4); local[..., 3] = 1.
    zero = torch.zeros_like(point)
    epsilon = depth.new_full(depth.shape, context.friction_epsilon)
    constitutive = ContactContext(stiffness, context.rho_n*eligible, context.rho_t*eligible,
                                  damping_material, material.friction[None], dual,
                                  context.c0_t, epsilon, context.dt,
                                  compiled_rows=bool(getattr(context,'compiled_rows',False)),
                                  normal_approach=normal_approach, trace_friction=getattr(context, 'trace_friction', False))
    result = evaluate(point, local, context.start_point, local, zero, zero, zero,
                      normal, force_depth, context.surface_velocity, constitutive)
    overlap = getattr(context, 'overlap_stabilization', None)
    if overlap is not None:
        onset, penalty, transition = overlap
        _, overlap_force, overlap_curvature = _normal_transition(depth - onset, transition)
        penalty = penalty * eligible
        normal_force = (penalty * overlap_force)[..., None] * normal
        result['force'] = result['force'] + torch.stack((-normal_force, normal_force), dim=-2)
    residual = None if terminal else -snapshot.ports.pullback(jacobian, result['force'])
    active = (load > 0) & (stiffness > 0) & (context.rho_n > 0)
    damping = damping_material * (damping_curvature if width else normal_displacement < 0) * active
    term=None
    if not only_force:
        elastic_curvature = stiffness * contact_curvature if width else stiffness
        normal_metric = (elastic_curvature + damping/context.dt)*active
        if overlap is not None:
            normal_metric = normal_metric + penalty * overlap_curvature
        normal_metric = normal_metric[..., None, None]*(normal[:, :, None]*normal[:, None, :])
        metric = normal_metric + result['tangent_solve_metric']
        if width or overlap is not None:
            result['normal_solve_metric'] = normal_metric
        term = snapshot.ports.metric_term(jacobian if live_jacobian else jacobian.detach(),
                                          metric if live_metric else metric.detach())
    result.update(residual=residual, metric_term=term, point=point, jacobian=jacobian,
                  raw_depth=depth, normal_load=load, damping_active=damping, active=active, force_eligible=eligible)
    if width:
        result['smooth_neural_activity'] = contact_curvature * active
    return result


class MeritCoefficients(NamedTuple):
    stiffness: torch.Tensor
    damping: torch.Tensor
    surface_shift: torch.Tensor
    limit: torch.Tensor
    initial_potential: torch.Tensor
    rho_floor: torch.Tensor


def prepare_merit(context, frozen):
    limit = context.material.friction[None] * frozen['normal_load']
    damping = context.material.damping[None] if getattr(context, 'contact_phase_damping', False) else frozen['damping_active']
    return MeritCoefficients(.5 * context.material.stiffness[None], .5 * damping / context.dt,
        context.surface_velocity * context.dt, limit, friction_potential(context.dual_t, limit),
        context.rho_t.clamp_min(1e-30))


def merit(snapshot, state, body_com, context, frozen, *, prepared=None):
    point, _, depth = snapshot.geometry(state, body_com,jacobian=False)
    return _merit_from_geometry(point,depth,snapshot.normal,context,frozen,prepared=prepared)


def _merit_tensor(snapshot, state, body_com, context, frozen):
    # The enclosing candidate evaluation validates these exact state/COM
    # tensors before invoking the compiler; do not replace those checks.
    point,_=snapshot.ports._geometry_tensor(state,body_com,jacobian=False)
    distance=((point[:,:,1]-point[:,:,0])*snapshot.normal).sum(-1)
    depth=snapshot.radius+snapshot.shape_margin-distance
    return _merit_from_geometry(point,depth,snapshot.normal,context,frozen)


def _merit_from_geometry(point, depth, normal, context, frozen, *, prepared=None):
    stiffness,damping,surface_shift,limit,initial_potential,rho_floor=(
        prepare_merit(context,frozen) if prepared is None else prepared)
    displacement = point[:, :, 1]-context.start_point[:, :, 1]-point[:, :, 0]+context.start_point[:, :, 0]
    normal_displacement = (displacement*normal).sum(-1)
    width = getattr(context, 'normal_transition_m', 0.)
    if width:
        elastic_energy, _, _ = _normal_transition(depth, width)
        damping_energy, _, _ = _normal_transition(-normal_displacement, width)
        energy = 2. * (stiffness * elastic_energy + damping * damping_energy)
    else:
        energy = stiffness*depth.clamp_min(0).square() + damping*normal_displacement.clamp_max(0).square()
    overlap = getattr(context, 'overlap_stabilization', None)
    if overlap is not None:
        onset, penalty, transition = overlap
        # The safety potential adds a normal correction without raising the
        # Coulomb limit computed from the authored material load.
        energy = energy + penalty * _normal_transition(depth - onset, transition)[0]
    displacement = displacement+surface_shift
    tangent = -(displacement-(displacement*normal).sum(-1, keepdim=True)*normal)+context.c0_t
    energy = energy+(friction_potential(context.dual_t+context.rho_t[..., None]*tangent,limit)-initial_potential)/rho_floor
    eligible = frozen.get('force_eligible')
    return energy if eligible is None else energy*eligible
