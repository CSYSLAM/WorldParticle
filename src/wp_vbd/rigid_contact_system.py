"""Complete rigid inertia/contact residual and positive sparse metric."""
from types import SimpleNamespace
from typing import NamedTuple
import math
import torch
from . import math3d as so3
from .data import State
from .mixed_metric import FrozenMixedMetric, MetricTerm, frozen_contact_term
from .rigid_contact_rows import ContactContext,evaluate,force_points,friction_potential,normal_transition
from .coarse_response import rigid_component_modes

RIGID_OVERLAP_STABILIZATION_GAIN = 4.


class ContactMetric(FrozenMixedMetric):
    def __init__(self,local,terms,dof,*,compiled_response_kernels=False):
        self.local=local.detach();self.terms=terms;self.dof=dof
        self.compiled_response_kernels=compiled_response_kernels


def begin(scene,start,contacts,dt,*,reuse_direct_geometry=False,tangent_inverse_mass_blocks=None):
    from dataclasses import replace as _dc_replace
    from .rigid_step_graph import _enabled, replay_padded
    n_c = len(contacts.owners)
    if (n_c and _enabled(
            scene, start.x, start.q, contacts.owners, contacts.points,
            contacts.offsets, contacts.normal, contacts.margins, contacts.material)):
        fixed = (start.x, start.q)
        cont = (contacts.owners, contacts.points, contacts.offsets, contacts.normal,
                contacts.margins, contacts.material, contacts.physical_margin)
        c_dims = (0, 0, 0, 0, 0, 0, 0)
        scale = float(scene.metadata.get('rigid_tangent_support_scale', 1.))
        def _fn(sx, sq, ow, pt, of, nm, mg, mt, pm):
            ct = _dc_replace(contacts, owners=ow, points=pt, offsets=of, normal=nm,
                             margins=mg, material=mt, physical_margin=pm)
            ctx = _begin_eager(scene, State(sx, sq, None, None), ct, dt,
                               reuse_direct_geometry=reuse_direct_geometry)
            if reuse_direct_geometry:
                o, q_, sk, sf, dp = ctx.rigid_start_geometry[1]
                return (o, q_, sk, sf, dp, ctx.c0_t, ctx.rho_n, ctx.rho_t, ctx.dual_t,
                        ctx.rigid_previous_force_points)
            return (ctx.depth0, ctx.c0_t, ctx.rho_n, ctx.rho_t, ctx.dual_t)
        out_dims = (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) if reuse_direct_geometry else (1, 1, 1, 1, 1)
        res = replay_padded(
            'rcs_begin', (id(scene), float(dt), scale, bool(reuse_direct_geometry)),
            n_c, fixed, cont, c_dims, out_dims, _fn)
        if reuse_direct_geometry:
            o, q_, sk, sf, dp, c0_t, rho_n, rho_t, dual_t, prev_fp = res
            ctx = SimpleNamespace(contacts=contacts, depth0=dp, c0_t=c0_t,
                                  rho_n=rho_n, rho_t=rho_t, dual_t=dual_t, dt=dt)
            ctx.rigid_start_geometry = (start, (o, q_, sk, sf, dp))
            ctx.rigid_previous_force_points = prev_fp
            return ctx
        dp, c0_t, rho_n, rho_t, dual_t = res
        return SimpleNamespace(contacts=contacts, depth0=dp, c0_t=c0_t,
                               rho_n=rho_n, rho_t=rho_t, dual_t=dual_t, dt=dt)
    return _begin_eager(scene,start,contacts,dt,reuse_direct_geometry=reuse_direct_geometry,tangent_inverse_mass_blocks=tangent_inverse_mass_blocks)


def _begin_eager(scene,start,contacts,dt,*,reuse_direct_geometry=False,tangent_inverse_mass_blocks=None):
    from .rigid_collision import supports
    geometry=contacts.geometry(scene,start)
    origin,orientation,_,surface,depth=geometry
    delta=surface[:,:,1]-surface[:,:,0];normal=contacts.normal
    c0_t=-(delta-(delta*normal).sum(-1,keepdim=True)*normal)
    rho_n,rho_t=supports(scene,start,contacts,dt)
    scale=float(scene.metadata.get('rigid_tangent_support_scale',1.))
    if not math.isfinite(scale) or scale<=0:raise ValueError('Finite positive rigid tangential support scale required')
    if tangent_inverse_mass_blocks is not None:
        from .stiffness_aware_delassus import rigid_schur_rho_t, schur_scale
        rho_t = rigid_schur_rho_t(scene, start, contacts, dt, tangent_inverse_mass_blocks) * schur_scale()
    else:
        rho_t = rho_t * scale
    context=SimpleNamespace(contacts=contacts,depth0=depth,c0_t=c0_t,rho_n=rho_n,rho_t=rho_t,dual_t=torch.zeros_like(delta),dt=dt)
    if reuse_direct_geometry and len(contacts.owners):
        # This packet belongs to one stateless direct solve and its fixed witnesses.
        context.rigid_start_geometry=(start,geometry)
        context.rigid_previous_force_points=force_points(origin,orientation,contacts.points,contacts.offsets)
    return context


def _contact_layer_approach(raw_depth, previous_depth, initial_depth, stabilization):
    # The normal spring is active after raw depth exceeds both zero and
    # its stabilized threshold. A newly active dashpot starts there.
    onset = (stabilization * initial_depth).clamp_min(0.)
    return torch.maximum(previous_depth, onset) - raw_depth


def _row_values(scene,c,x,q,previous_x,previous_q,depth0,c0_t,rho_n,rho_t,dual_t,dt,*,prepared_start=None,
                prepared_current=None,previous_force_points=None,terminal=False):
    """Pure physical row evaluation; no query, cache or history publication."""
    state=State(x,q,None,None);material_start=State(previous_x,previous_q,None,None)
    origin,q,skeleton,surface,raw=c.geometry(scene,state) if prepared_current is None else prepared_current
    if not len(c.owners):
        empty=raw;return {'residual':state.x.new_zeros(len(state.x),scene.n,6),'terms':[],'active':empty.bool(),'raw_depth':raw,'effective_depth':raw,'normal_load':empty,'tangent_residual':surface[:,:,0],'tangent_force':surface[:,:,0],'valid':empty.new_ones(empty.shape,dtype=torch.bool),'damping_active':empty}
    previous_origin,previous_q,old_skeleton,old_surface,previous_depth=(
        c.geometry(scene,material_start) if prepared_start is None else prepared_start)
    alpha=scene.metadata['contact_alpha'];effective=torch.where(raw<0,raw,raw-alpha*depth0)
    normal_load=c.material[None]*effective.clamp_min(0)
    phase_approach = (_contact_layer_approach(raw, previous_depth, depth0, alpha) / dt
                      if getattr(scene, 'residual_rigid_contact_phase_damping', False) else None)
    damping_width = getattr(scene, 'residual_rigid_damping_transition_m', 0.)
    damping_curvature = None
    if damping_width:
        _, damping_force, damping_curvature = normal_transition(-phase_approach * dt, damping_width)
        phase_approach = -damping_force / dt
    # At the finite normal ALM fixed point lambda_n=K*C. Inserting it into
    # k_eff*C+s*lambda gives exactly K*C for every positive numerical rho.
    # Tangential Coulomb duals remain explicit and are not eliminated.
    dual=dual_t+normal_load[...,None]*c.normal
    ctx=ContactContext(c.material[None],rho_n,rho_t,c.damping[None],c.mu[None],dual,(1-alpha)*c0_t,c.mu.new_full((1,len(c.mu)),scene.metadata['friction_epsilon']),dt,
                       compiled_rows=bool(getattr(scene,'compiled_contact_rows',False)),normal_approach=phase_approach,
                       normal_damping_curvature=damping_curvature)
    result=evaluate(origin,q,previous_origin,previous_q,scene.body_com[c.owners],c.points,c.offsets,c.normal,effective,c.surface_velocity,ctx,
                    previous_force_points=previous_force_points,force_replay=getattr(scene, 'rigid_force_replay', None))
    active=(normal_load>0)&(c.material[None]>0)&scene.movable[c.owners].any(-1)[None]
    result.update(active=active,raw_depth=raw,normal_load=normal_load,surface=surface)
    if terminal:
        # Force/torque and all row validity checks still run. There is no next
        # iterate to consume the residual, slip feature or damping metric.
        return result
    approach=phase_approach if phase_approach is not None else (
        ((skeleton[:,:,1]-old_skeleton[:,:,1]-skeleton[:,:,0]+old_skeleton[:,:,0])*c.normal).sum(-1)/dt)
    damping=c.damping[None]*(approach<0 if damping_curvature is None else damping_curvature)*active
    from .linearization_mode import force_only
    only_force=force_only()
    normal_weight=(c.material[None]+damping/dt)*active
    if not only_force:
        overlap_onset = getattr(scene, 'residual_rigid_overlap_onset_m', 0.)
        if overlap_onset:
            overlap = raw - c.physical_margin - overlap_onset
            normal_weight = normal_weight + RIGID_OVERLAP_STABILIZATION_GAIN * c.material[None] * (overlap > 0.)
        normal_j=torch.einsum('ri,brsij->brsj',c.normal,result['relative_skeleton_jacobian'])[:,:,None]
        eigen,frame=so3.eigh_zero_safe(result['tangent_solve_metric'].detach())
        tangent_j=torch.einsum('bric,brsij->brcsj',frame,result['relative_surface_jacobian'])
    residual=state.x.new_zeros(len(state.x),scene.n,6)
    wrench=torch.cat((result['force'],result['torque']),-1)
    residual=residual.index_add(1,c.owners.flatten(),-wrench.flatten(1,2))
    slip=surface[:,:,1]-old_surface[:,:,1]-surface[:,:,0]+old_surface[:,:,0]+c.surface_velocity*dt
    tangent=-(slip-(slip*c.normal).sum(-1,keepdim=True)*c.normal)+(1-alpha)*c0_t
    result.update(residual=residual*scene.dof,effective_depth=effective,tangent_residual=tangent,skeleton=skeleton,damping_active=damping)
    if not only_force:
        result.update(_normal_j=normal_j.detach(),_normal_weight=normal_weight[...,None].detach(),
                      _tangent_j=tangent_j.detach(),_tangent_weight=eigen.clamp_min(0).detach())
    return result


def rows(scene,state,start,context,*,terminal=False):
    c=context.contacts;previous=getattr(context,'material_start',start)
    arguments=(scene,c,state.x,state.q,previous.x,previous.q,context.depth0,context.c0_t,
               context.rho_n,context.rho_t,context.dual_t,context.dt)
    if getattr(scene,'contact_row_checkpointing',False) and torch.is_grad_enabled() and len(c.owners):
        from torch.utils.checkpoint import checkpoint
        # Tensor inputs bind this evaluation's numerical duals and poses.
        # Recomputing the pure rows never reads the subsequently updated
        # context/scene candidates and never repeats an accepted transaction.
        result=checkpoint(_row_values,*arguments,use_reentrant=False,preserve_rng_state=False)
    else:
        initial=getattr(context,'rigid_start_geometry',None)
        accepted=getattr(context,'rigid_accepted_geometry',None)
        prepared=initial is not None and previous is initial[0]
        result=_row_values(*arguments,prepared_start=initial[1] if prepared else None,
                           previous_force_points=context.rigid_previous_force_points if prepared else None,
                           prepared_current=accepted[1] if accepted is not None and state is accepted[0] else None,
                           terminal=terminal)
    from .linearization_mode import force_only
    if force_only():result['terms']=[]
    if len(c.owners) and not force_only():
        compact=bool(getattr(scene,'compact_frozen_contact_metric',False))
        result['terms']=[frozen_contact_term(c,result.pop('_normal_j'),result.pop('_normal_weight'),compact=compact,cache_name='_normal_metric_selection'),
                         frozen_contact_term(c,result.pop('_tangent_j'),result.pop('_tangent_weight'),compact=compact,cache_name='_tangent_metric_selection')]
        if getattr(scene, 'residual_rigid_geometric_metric', False) and not terminal:
            # The second derivative of a rotated witness on an exponential
            # ray is bounded by its COM lever arm. Use that bound for the
            # force-weighted curvature missing from the local Gauss–Newton block.
            center = state.x[:, c.owners]
            lever = torch.maximum((result['skeleton'] - center).norm(dim=-1),
                                  (result['surface'] - center).norm(dim=-1))
            bound = math.sqrt(2.) * result['force'].norm(dim=-1) * lever
            owners = c.owners.reshape(-1, 1)
            basis = torch.eye(6, dtype=bound.dtype, device=bound.device)[3:]
            jacobian = basis.reshape(1, 1, 3, 1, 6).expand(len(bound), len(owners), -1, -1, -1)
            weight = bound.flatten(1)[..., None].expand(-1, -1, 3)
            result['terms'].append(MetricTerm(owners, jacobian, weight))
    return result


def system(scene,state,start,tx,tq,context):
    dt=context.dt;rotation=so3.matrix(state.q)
    angular=rotation@scene.inertia@rotation.transpose(-1,-2)/dt**2
    angle=so3.log(so3.multiply(state.q,so3.conjugate(tq)))
    residual=torch.cat((scene.mass[None,:,None]/dt**2*(state.x-tx),(angular@angle[...,None])[...,0]),-1)
    eye=torch.eye(3,device=state.x.device,dtype=state.x.dtype)
    local=state.x.new_zeros(len(state.x),scene.n,6,6)
    local[...,:3,:3]=scene.mass[None,:,None,None]/dt**2*eye;local[...,3:,3:]=angular
    contact=rows(scene,state,start,context)
    metric=ContactMetric(local,contact['terms'],scene.dof,
                         compiled_response_kernels=bool(getattr(scene,'compiled_response_kernels',False)))
    return (residual+contact['residual'])*scene.dof,metric,contact


def coarse(scene,state):
    blocks=[]
    batched=bool(getattr(scene,'component_batch',False))
    if batched:
        from .component_batch import layout
        groups=layout(scene);center=groups.centers(state.x)
        packed_modes=rigid_component_modes(state.x,center[:,groups.labels],scene.dof).double()
    if (getattr(scene,'compiled_response_kernels',False) and getattr(scene,'response_topology_cache',True)
            and not torch.is_grad_enabled()):
        from .response_topology import mobile_components
        members=mobile_components(scene)
    else:members=[ids[scene.movable[ids]] for ids in scene.interaction_entities]
    for ids in members:
        if not len(ids):continue
        if batched:modes=packed_modes[:,ids]
        else:
            center=(state.x[:,ids]*scene.mass[ids][None,:,None]).sum(1,keepdim=True)/scene.mass[ids].sum()
            modes=rigid_component_modes(state.x[:,ids],center,scene.dof[ids]).double()
        blocks.append((SimpleNamespace(ids=ids),modes,None,None,None))
    return SimpleNamespace(blocks=blocks)


def relation_features(scene,state,start,context,contact,feedback):
    c=context.contacts;b=len(state.x);r=len(c.owners);length=scene.length;dt=context.dt
    value=state.x.new_zeros(b,r,9);parameter=torch.zeros_like(value);rate=torch.zeros_like(value)
    value[...,0]=contact['effective_depth']/length;value[...,1:4]=contact['tangent_residual']/length
    value[...,4]=contact['normal_load']*dt**2/(scene.mass[c.owners].sum(-1)[None].clamp_min(1e-30)*length)
    if getattr(context,'matched_contact_history',False):
        value[...,5:8]=context.dual_t*dt**2/(scene.mass[c.owners].sum(-1)[None,:,None].clamp_min(1e-30)*length)
        value[...,8]=(c.match_index>=0).to(value.dtype)[None]
        parameter[...,5]=float(scene.metadata['contact_matching_policy']['mode']=='sticky')
    parameter[...,0]=torch.log1p(c.material*length**2)/10;parameter[...,1]=torch.log1p(c.damping*length**2/dt)/10
    parameter[...,2]=c.mu;parameter[...,3]=c.margins.sum(-1)/length;parameter[...,4]=scene.metadata['friction_epsilon']*dt/length
    rate[...,0]=((state.v[:,c.owners[:,1]]-state.v[:,c.owners[:,0]])*c.normal).sum(-1)*dt/length
    scalar=torch.stack((contact['active'].to(value.dtype),value.new_full((b,r),math.log(dt)),torch.log1p(scene.mass[c.owners].sum(-1))[None].expand(b,-1),feedback[:,c.owners[:,0]],torch.ones_like(value[...,0])),-1)
    return torch.cat((value,parameter,rate,scalar),-1)


def _inertia_merit(scene, state, tx, tq, dt):
    angle=so3.log(so3.multiply(so3.conjugate(state.q),tq))
    return .5*scene.mass[None]/dt**2*(state.x-tx).square().sum(-1)+.5*(angle*(scene.inertia@angle[...,None])[...,0]).sum(-1)/dt**2


class MeritCoefficients(NamedTuple):
    damping: torch.Tensor
    surface_shift: torch.Tensor
    tangent_origin: torch.Tensor
    limit: torch.Tensor
    initial_potential: torch.Tensor
    rho_floor: torch.Tensor
    shares: tuple


class PreparedMerit(NamedTuple):
    zero: torch.Tensor
    geometry: tuple
    coefficients: MeritCoefficients


def _merit_coefficients(scene, context, frozen):
    contacts = context.contacts
    limit = contacts.mu[None] * frozen['normal_load']
    mobile = scene.movable[contacts.owners]
    count = mobile.sum(-1).clamp_min(1)
    damping = (contacts.damping[None] if getattr(scene, 'residual_rigid_contact_phase_damping', False)
               else frozen['damping_active'])
    return MeritCoefficients(
        .5 * damping / context.dt, contacts.surface_velocity * context.dt,
        (1 - scene.metadata['contact_alpha']) * context.c0_t, limit,
        friction_potential(context.dual_t, limit), context.rho_t.clamp_min(1e-30),
        tuple((mobile[:, side] / count)[None] for side in (0, 1)))


def prepare_merit(scene, start, tx, tq, context, frozen):
    """Prepare the no-inertia contact merit for one fixed line search."""
    contacts = context.contacts
    zero = torch.zeros_like(_inertia_merit(scene, start, tx, tq, context.dt))
    if not len(contacts.owners):
        return lambda state: zero
    prepared = PreparedMerit(
        zero, contacts.geometry(scene, getattr(context, 'material_start', start)),
        _merit_coefficients(scene, context, frozen))
    return lambda state: _merit(scene, state, start, tx, tq, context, frozen,
                                include_inertia=False, prepared=prepared)


def merit(scene,state,start,tx,tq,context,frozen,*,include_inertia=True):
    return _merit(scene,state,start,tx,tq,context,frozen,include_inertia=include_inertia)


def _merit(scene,state,start,tx,tq,context,frozen,*,include_inertia=True,tensor_geometry=False,prepared=None):
    dt=context.dt;c=context.contacts
    if prepared is None:
        energy=_inertia_merit(scene,state,tx,tq,dt)
        if not include_inertia:energy=torch.zeros_like(energy)
    else:
        energy=prepared.zero
    if not len(c.owners) and not torch.is_grad_enabled():return energy
    geometry=c._geometry_uncached if tensor_geometry else c.geometry
    _,_,skeleton,surface,raw=geometry(scene,state)
    old_geometry=(geometry(scene,getattr(context,'material_start',start)) if prepared is None else prepared.geometry)
    _,_,old_skeleton,old_surface,previous_depth=old_geometry
    alpha=scene.metadata['contact_alpha'];effective=torch.where(raw<0,raw,raw-alpha*context.depth0)
    pair=.5*c.material[None]*effective.clamp_min(0).square()
    overlap_onset = getattr(scene, 'residual_rigid_overlap_onset_m', 0.)
    if overlap_onset:
        # Penalize excessive physical overlap in the residual objective.
        # Coulomb limits still use loads from the authored contact law.
        overlap = (raw - c.physical_margin - overlap_onset).clamp_min(0.)
        pair = pair + .5 * RIGID_OVERLAP_STABILIZATION_GAIN * c.material[None] * overlap.square()
    if getattr(scene, 'residual_rigid_contact_phase_damping', False):
        normal_displacement = _contact_layer_approach(raw, previous_depth, context.depth0, alpha)
    else:
        normal_displacement=((skeleton[:,:,1]-old_skeleton[:,:,1]-skeleton[:,:,0]+old_skeleton[:,:,0])*c.normal).sum(-1)
    damping,surface_shift,tangent_origin,limit,initial_potential,rho_floor,shares=(
        _merit_coefficients(scene,context,frozen) if prepared is None else prepared.coefficients)
    damping_width = getattr(scene, 'residual_rigid_damping_transition_m', 0.)
    damping_energy = (2 * normal_transition(-normal_displacement, damping_width)[0] if damping_width
                      else normal_displacement.clamp_max(0).square())
    pair=pair+damping*damping_energy
    displacement=surface[:,:,1]-old_surface[:,:,1]-surface[:,:,0]+old_surface[:,:,0]+surface_shift
    tangent=-(displacement-(displacement*c.normal).sum(-1,keepdim=True)*c.normal)+tangent_origin
    trial=context.dual_t+context.rho_t[...,None]*tangent
    pair=pair+(friction_potential(trial,limit)-initial_potential)/rho_floor
    for side,share in enumerate(shares):energy=energy.index_add(1,c.owners[:,side],pair*share)
    return energy
