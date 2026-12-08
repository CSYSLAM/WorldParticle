"""Prototype VF/EE constitutive rows on four real particle owners.

Only local laws and a frozen geometry snapshot are defined here. Candidate
completeness, a collision path guard and solver/training admission are separate.
"""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import torch

from .contact_ports import PointPorts


def normal_potential(distance, margin, stiffness, *, energy_only=False):
    """Pinned C2 log barrier with its finite quadratic continuation."""
    finite, nonnegative = torch.stack((
        torch.isfinite(distance).all() & torch.isfinite(margin).all() & torch.isfinite(stiffness).all(),
        ((margin >= 0).all() & (stiffness >= 0).all()),
    )).tolist()
    if not finite:
        raise ValueError('Finite self-contact geometry and material required')
    if not nonnegative:raise ValueError('Nonnegative self-contact margin and stiffness required')
    tau=torch.where(margin>0,.5*margin,torch.ones_like(margin))
    minimum=torch.minimum(margin.new_full(margin.shape,1e-5),.5*tau)
    k2=tau.square()*stiffness
    safe=distance.clamp_min(minimum)
    logarithmic=.5*k2-k2*torch.log(safe/tau)
    at_min=.5*k2-k2*torch.log(minimum/tau)
    low=distance-minimum
    extension=at_min-k2/minimum*low+.5*k2/minimum.square()*low.square()
    energy=torch.where(distance>=tau,.5*stiffness*(margin-distance).square(),torch.where(distance>minimum,logarithmic,extension))
    active=(margin>0)&(distance<margin)
    if energy_only:return torch.where(active,energy,0.)
    gradient=torch.where(distance>=tau,stiffness*(distance-margin),torch.where(distance>minimum,-k2/safe,k2*(distance-2*minimum)/minimum.square()))
    hessian=torch.where(distance>=tau,stiffness,torch.where(distance>minimum,k2/safe.square(),k2/minimum.square()))
    return tuple(torch.where(active,value,0.) for value in (energy,gradient,hessian))


def safe_norm(vector):
    square=vector.square().sum(-1)
    return torch.where(square>0,torch.sqrt(torch.where(square>0,square,torch.ones_like(square))),0.)


def friction_factor(tangent,epsilon):
    distance=safe_norm(tangent)
    positive=torch.where(epsilon>0,epsilon,torch.ones_like(epsilon))
    coefficient=torch.where(distance>epsilon,1/distance.clamp_min(1e-30),(2-distance/positive)/positive)
    return torch.where((distance>0)|(epsilon>0),coefficient,0.)


def friction_potential(tangent,epsilon):
    distance=safe_norm(tangent)
    positive=torch.where(epsilon>0,epsilon,torch.ones_like(epsilon))
    # Keep the nonzero-slip arithmetic. At rest the Cartesian quadratic
    # supplies the curvature that the safe norm's zero branch removes.
    square = torch.where(distance > 0., distance.square(), tangent.square().sum(-1))
    slide=(distance>epsilon)|(epsilon==0)
    return torch.where(slide,distance-epsilon/3,square/positive-distance.pow(3)/(3*positive.square()))


@dataclass
class SelfPointContacts:
    ports: PointPorts
    normal: torch.Tensor
    margin: torch.Tensor
    kind: torch.Tensor

    def __post_init__(self):
        count=len(self.ports.owners)
        if self.normal.shape!=(count,3) or self.margin.shape!=(count,) or self.kind.shape!=(count,):
            raise ValueError('Complete self-contact row geometry required')
        rigid_owner=self.ports.body_mask[self.ports.ids]&(self.ports.owners>=0)
        if self.kind.dtype!=torch.long or bool(self.ports.rigid.any() | rigid_owner.any()) or not bool(torch.isin(self.kind,self.kind.new_tensor([9,10])).all()):
            raise ValueError('Self-contact requires real particle VF=9 or EE=10 ports')
        if not bool(torch.isfinite(self.normal).all() & torch.isfinite(self.margin).all()) or bool((self.margin<0).any()):
            raise ValueError('Finite nonnegative self-contact margin required')
        if bool(((self.normal.square().sum(-1)-1).abs()>1e-8).any()):raise ValueError('Unit self-contact normal required')

    def geometry(self,state,body_com,*,jacobian=True):
        point,jacobian=self.ports.geometry(state,body_com,jacobian=jacobian)
        distance=((point[:,:,1]-point[:,:,0])*self.normal).sum(-1)
        return point,jacobian,distance


def begin(snapshot,start,body_com,dt,stiffness,damping,friction,friction_epsilon,*,material_start=None):
    if not math.isfinite(dt) or dt<=0 or not math.isfinite(friction_epsilon) or friction_epsilon<0:
        raise ValueError('Positive physical dt and finite friction smoothing required')
    values = (stiffness,damping,friction)
    if (any(value.shape!=snapshot.margin.shape for value in values) or
            not bool(torch.stack([(torch.isfinite(value) & (value >= 0)).all() for value in values]).all())):
        raise ValueError('Finite nonnegative per-row self-contact material required')
    previous=snapshot.geometry(start if material_start is None else material_start,body_com,jacobian=False)[0]
    return SimpleNamespace(start_point=previous,dt=dt,stiffness=stiffness,damping=damping,friction=friction,epsilon=friction_epsilon*dt)


def _row_values(snapshot,x,q,body_com,start_point,dt,stiffness,damping_coefficient,friction,epsilon,factorized,allowed_overlap,
                compact_forces=False, live_metric=False):
    """Pure continuous rows: no query, history advance or metric-cache writes."""
    state=SimpleNamespace(x=x,q=q)
    point,jacobian,distance=snapshot.geometry(state,body_com,jacobian=not factorized);normal=snapshot.normal
    displacement=point[:,:,1]-start_point[:,:,1]-point[:,:,0]+start_point[:,:,0]
    normal_displacement=(displacement*normal).sum(-1)
    tangent=displacement-normal_displacement[...,None]*normal
    physical_active=(snapshot.margin>0)&(distance<snapshot.margin)
    active=physical_active&((stiffness+damping_coefficient)>0)
    from .linearization_mode import force_only
    if compact_forces and factorized and force_only() and not torch.is_grad_enabled() and len(snapshot.kind) >= 4096:
        if not bool(torch.isfinite(distance).all()):
            raise ValueError('Finite self-contact geometry and material required')
        selected = torch.where(active.any(0))[0]
        energy, load, damping, force = _active_force_values(
            distance[:, selected], snapshot.margin[selected], stiffness[selected], damping_coefficient[selected],
            friction[selected], physical_active[:, selected], normal_displacement[:, selected], tangent[:, selected],
            normal[selected], dt, epsilon)[:4]
        residual = -snapshot.ports.pullback(None, force, rows=selected)
        empty = torch.zeros_like(distance)
        energy, load, damping = (empty.index_copy(1, selected, value) for value in (energy, load, damping))
        force = force.new_zeros(len(force), len(snapshot.kind), 2, 3).index_copy(1, selected, force)
    else:
        energy, load, damping, force, hessian, friction_weight = _active_force_values(
            distance, snapshot.margin, stiffness, damping_coefficient, friction, physical_active,
            normal_displacement, tangent, normal, dt, epsilon)
        residual=-snapshot.ports.pullback(jacobian,force)
    metric = None
    if not force_only():
        nn = normal[:, :, None] * normal[:, None, :]
        projector = torch.eye(3, device=distance.device, dtype=distance.dtype) - nn
        metric = (hessian + damping / dt)[..., None, None] * nn + friction_weight[..., None, None] * projector
        if not live_metric:
            metric = metric.detach()
    return {'point':point,'jacobian':jacobian,'distance':distance,'raw_depth':snapshot.margin-distance,
            'force':force,'residual':residual,'_metric':metric,'normal_load':load,'damping_active':damping,
            'tangent_displacement':tangent,'active':active,'normal_energy':energy,
            'valid':torch.isfinite(distance)&torch.where(allowed_overlap[None]>0,distance>=-allowed_overlap[None],distance>0),
            # Native self friction is direct regularized Coulomb, not an ALM
            # state. No numerical tangent dual is advanced for these rows.
            'tangent_force':torch.zeros_like(force[:, :, 0])}


def _active_force_values(distance, margin, stiffness, damping_coefficient, friction, physical_active,
                         normal_displacement, tangent, normal, dt, epsilon):
    energy, gradient, hessian = normal_potential(distance, margin, stiffness)
    load = -gradient
    damping = damping_coefficient * physical_active * (normal_displacement / dt < -1e-6)
    coefficient = friction_factor(tangent, distance.new_tensor(epsilon))
    friction_weight = friction * load * coefficient
    endpoint_force = (load - damping * normal_displacement / dt)[..., None] * normal - friction_weight[..., None] * tangent
    force = torch.stack((-endpoint_force, endpoint_force), -2)
    # The pinned Newton solve metric uses a zero contribution at exact rest.
    metric_weight=torch.where((tangent!=0).any(-1),friction_weight,0.)
    return energy, load, damping, force, hessian, metric_weight


def rows(snapshot,state,body_com,context,*,terminal=False):
    if terminal:
        distance = snapshot.geometry(state, body_com, jacobian=False)[-1]
        allowed = getattr(context, 'allowed_overlap', state.x.new_zeros(len(snapshot.kind)))[None]
        active = (snapshot.margin > 0) & (distance < snapshot.margin) & ((context.stiffness + context.damping) > 0)
        valid = torch.isfinite(distance) & torch.where(allowed > 0, distance >= -allowed, distance > 0)
        return dict(active=active, raw_depth=snapshot.margin - distance, valid=valid,
                    tangent_force=state.x.new_zeros((*distance.shape, 3)))
    live_metric = getattr(context, 'live_row_metric', False)
    compact = getattr(context, 'compact_frozen_contact_metric', False) and not live_metric
    factorized=compact and not snapshot.ports.has_rigid and not snapshot.ports.has_repeated_owners and state.q.dtype==state.x.dtype==body_com.dtype
    arguments=(snapshot,state.x,state.q,body_com,context.start_point,context.dt,
               context.stiffness,context.damping,context.friction,context.epsilon,factorized,
               getattr(context,'allowed_overlap',state.x.new_zeros(len(snapshot.kind))),
               getattr(context,'compact_self_contact_forces',False), live_metric)
    if getattr(context,'contact_row_checkpointing',False) and torch.is_grad_enabled() and len(snapshot.kind):
        from torch.utils.checkpoint import checkpoint
        # Bind this round's tensors/scalars explicitly. The live context and
        # geometry oracle may have advanced by the time backward recomputes.
        result=checkpoint(_row_values,*arguments,use_reentrant=False,preserve_rng_state=False)
    else:result=_row_values(*arguments)
    jacobian=result['jacobian']
    metric_ports=getattr(snapshot,'metric_ports',snapshot.ports)
    from .linearization_mode import force_only
    metric=result.pop('_metric')
    result['metric_term']=None if force_only() else metric_ports.metric_term(None if jacobian is None else jacobian.detach(),metric,compact=compact)
    return result


def project_contact_rates(scene, state, snapshot, accepted, dt):
    """Resolve approaching terminal rates at loaded material witnesses."""
    distance = snapshot.geometry(state, scene.body_com, jacobian=False)[-1]
    threshold = snapshot.margin
    if scene.metadata.get('preemptive_self_contact_rates', False):
        # The global bound only culls pairs that cannot close the gap.
        # The weighted normal velocity below decides each actual impulse.
        speed = state.v.norm(dim=-1).amax(dim=-1, keepdim=True)
        travel = (2. * speed * dt).clamp_max(.5 * scene.geometry_oracle.motion_budget)
        threshold = threshold + travel
    eligible = (distance < threshold) & accepted[:, None]
    selected = torch.where(eligible.any(0))[0]
    if not len(selected):
        return state
    ports = snapshot.ports
    ids = ports.ids[selected]
    weight = ports.weights[selected]
    jacobian = (weight[:, 1] - weight[:, 0])[..., None] * snapshot.normal[selected, None]
    movable = scene.movable[ids]
    mass = scene.mass
    inverse = torch.where(scene.movable, mass.clamp_min(1e-30).reciprocal(), 0.)
    direction = inverse[ids, None] * jacobian
    mobility = (direction * jacobian).sum((-1, -2))
    allowed_approach = (distance[:, selected] - .25 * snapshot.margin[selected]).clamp_min(0.) / dt
    velocity = state.v
    for _ in range(2):
        closing = -(jacobian * velocity[:, ids]).sum((-1, -2)) - allowed_approach
        active = eligible[:, selected] & (closing > 0.) & (mobility > 0.)
        if not bool(active.any()):
            break
        owners = ids.flatten()
        degree = state.x.new_zeros(state.x.shape[:2]).index_add(
            1, owners, (active[..., None] & movable & (weight > 0.).any(1)).flatten(1).to(state.x))
        scale = degree[:, ids].amax(-1).clamp_min(1.)
        impulse = torch.where(active, closing / (scale * mobility).clamp_min(1e-30), 0.)
        change = torch.zeros_like(velocity).index_add(
            1, owners, (direction * impulse[..., None, None]).flatten(1, 2))
        # The normal impulses oppose measured relative motion, including
        # known clamp motion. Limit their coupled kinetic contribution.
        work = (impulse * closing).sum(-1)
        kinetic = (change.square().sum(-1) * mass).sum(-1)
        fraction = (work / kinetic.clamp_min(1e-30)).clamp(0., 1.)
        velocity = velocity + fraction[:, None, None] * change
    from .data import State
    return State(state.x, state.q, velocity, state.omega, state.history)


def merit(snapshot,state,body_com,context,frozen):
    point,_,distance=snapshot.geometry(state,body_com,jacobian=False);normal=snapshot.normal
    displacement=point[:,:,1]-context.start_point[:,:,1]-point[:,:,0]+context.start_point[:,:,0]
    dn=(displacement*normal).sum(-1);tangent=displacement-dn[...,None]*normal
    normal_energy=normal_potential(distance,snapshot.margin,context.stiffness,energy_only=True)
    damping=.5*frozen['damping_active']/context.dt*dn.clamp_max(0).square()
    friction=context.friction*frozen['normal_load']*friction_potential(tangent,distance.new_tensor(context.epsilon))
    return normal_energy+damping+friction
