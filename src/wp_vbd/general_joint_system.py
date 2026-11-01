"""Finite joint rows combined with the independent rigid contact residual."""
import math
import torch
from .mixed_metric import MetricTerm
from . import rigid_contact_system as contact
from .general_joint_rows import evaluate


def begin(scene,start,candidates,dt):
    context=contact.begin(scene,start,candidates,dt)
    if start.history is None or set(start.history)!={'joint_angle_prev'}:raise ValueError('Joint winding history is required and must be restored on restart')
    context.previous_angle=start.history['joint_angle_prev'];context.joint_start=scene.joint_coordinates(start,context.previous_angle)
    context.targets,context.target_rates,context.efforts=scene.joint_controls
    return context


def joint_rows(scene,state,context,*,frozen_bound=None):
    current=scene.joint_coordinates(state,context.previous_angle)
    result=evaluate(scene.joint_spec,current,context.joint_start,context.dt,context.targets,context.target_rates,frozen_bound=frozen_bound)
    # Scalar joint efforts perform virtual work in the same objective axes.
    enabled=scene.joint_spec.enabled[None,:,None]
    effort=context.efforts*enabled
    result['pair_residual']=result['pair_residual']-torch.einsum('bjcsi,bjc->bjsi',current.axis_jacobian,effort)
    result['energy']=result['energy']-(effort*current.axis).sum(-1)
    return result


def merge(scene,state,result,joint):
    ids=scene.joint_spec.owners
    result['residual']=result['residual'].index_add(1,ids.flatten(),joint['pair_residual'].flatten(1,2))*scene.dof
    result['terms']=[*result['terms'],MetricTerm(ids,joint['jacobian'].detach(),joint['weight'].detach())]
    result['valid']=torch.cat((result['valid'],joint['valid']),-1);result['joint_rows']=joint
    return result


def rows(scene,state,start,context):return merge(scene,state,contact.rows(scene,state,start,context),joint_rows(scene,state,context))


def system(scene,state,start,tx,tq,context):
    residual,metric,result=contact.system(scene,state,start,tx,tq,context)
    merged=merge(scene,state,result,joint_rows(scene,state,context))
    joint=merged['joint_rows'];ids=scene.joint_spec.owners
    residual=residual+state.x.new_zeros(residual.shape).index_add(1,ids.flatten(),joint['pair_residual'].flatten(1,2))*scene.dof
    return residual,contact.ContactMetric(metric.local,merged['terms'],scene.dof),merged


def merit(scene,state,start,tx,tq,context,frozen):
    energy=contact.merit(scene,state,start,tx,tq,context,frozen)
    joint=joint_rows(scene,state,context,frozen_bound=frozen['joint_rows']['bound_lower']);ids=scene.joint_spec.owners
    mobile=scene.movable[ids];count=mobile.sum(-1).clamp_min(1)
    for side in (0,1):energy=energy.index_add(1,ids[:,side],joint['energy']*(mobile[:,side]/count)[None])
    return energy


def relation_features(scene,state,start,context,result,feedback):
    base=contact.relation_features(scene,state,start,context,result,feedback)
    s=scene.joint_spec;j=result['joint_rows'];current=j['coordinates'];dt=context.dt;length=scene.length;b=len(state.x);n=len(s.owners)
    scale=state.x.new_tensor([1/length]*3+[1.]*3)
    target=torch.where((s.limit_k>0)&((s.lower>-1e10)|(s.upper<1e10)),torch.minimum(torch.maximum(context.targets,s.lower),s.upper),context.targets)
    bound=torch.where(j['bound_lower'],s.lower,s.upper);bound=torch.where(torch.isfinite(bound)&(bound.abs()<1e10),bound,current.axis.detach())
    errors=[current.structural,current.axis-target,current.axis-bound]
    rates=[current.structural-context.joint_start.structural,current.axis-context.joint_start.axis,current.axis-context.joint_start.axis]
    stiffness=[s.stiffness,s.drive_k,s.limit_k];damping=[s.damping,s.drive_d,s.limit_d]
    features=[];active=scene.joint_potential().reshape(3,n)
    mass=scene.mass[s.owners].sum(-1);scalar_feedback=feedback[:,s.owners[:,0]]
    for group in range(3):
        value=state.x.new_zeros(b,n,9);value[...,:6]=errors[group]*scale
        parameter=torch.zeros_like(value);parameter[...,:6]=torch.log1p(stiffness[group]/scale.square())/10
        parameter[...,6:8]=torch.stack((torch.log1p((damping[group][:,:3]*length**2/dt).sum(-1))/10,torch.log1p((damping[group][:,3:]/dt).sum(-1))/10),-1)
        rate=torch.zeros_like(value);rate[...,:6]=rates[group]*scale
        scalar=torch.stack((active[group][None].expand(b,-1).to(value.dtype),value.new_full((b,n),math.log(dt)),torch.log1p(mass)[None].expand(b,-1),scalar_feedback,torch.ones_like(scalar_feedback)),-1)
        features.append(torch.cat((value,parameter,rate,scalar),-1))
    return torch.cat((base,*features),1)


coarse=contact.coarse
