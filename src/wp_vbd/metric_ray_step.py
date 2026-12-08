"""Physical curvature scaling of an existing contact proposal.

Each interaction component uses min(1, -R.d / d.H.d). This changes the
proposal, not the force, metric, iteration count or acceptance predicate.
The scale can participate in backpropagation inside the selected branch.
The validity masks and nonlinear line-search decisions stay discrete.
"""
import torch

from .protected_response import metric_action


def scale_global_proposal(metric, residual, update):
    """Use the local energy minimum along one differentiable proposal ray."""
    descent = -(residual * update).sum((1, 2))
    curvature = (update * metric_action(metric, update)).sum((1, 2))
    limited = torch.isfinite(descent) & torch.isfinite(curvature) & (descent > 0) & (descent < curvature)
    denominator = torch.where(limited, curvature, 1.)
    numerator = torch.where(limited, descent, 1.)
    scale = numerator / denominator
    return update * scale[:, None, None], scale


def scale_proposal(scene, metric, residual, update, *, differentiate=False):
    if residual.shape!=update.shape or update.ndim!=3 or update.shape[1:]!=(scene.n,6):
        raise ValueError('Matched batch of physical six-slot residuals and proposals required')
    live = differentiate and torch.is_grad_enabled()
    with torch.set_grad_enabled(live):
        image=metric_action(metric,update)
        scales=torch.ones_like(update[...,0])
        valid=torch.ones(len(update),device=update.device,dtype=torch.bool)
        details=[]
        # Fixed singleton pins contribute identically zero work/curvature.
        # Reuse the same active component cache as the neural response.
        active=getattr(scene,'_vector_active_components',range(len(scene.interaction_entities)))
        for index in active:
            ids=scene.interaction_entities[index]
            numerator=-(residual[:,ids]*update[:,ids]).sum((1,2))
            denominator=(update[:,ids]*image[:,ids]).sum((1,2))
            good=torch.isfinite(numerator)&torch.isfinite(denominator)&(numerator>=0)&(denominator>=0)
            repaired=torch.zeros_like(good)
            if getattr(scene,'metadata',{}).get('repair_metric_ray_roundoff',False) and update.dtype==torch.float64:
                # A coarse direction that is analytically zero can retain
                # signed projection roundoff. Discard only sub-resolution
                # directions; the returned zero has exactly zero work and
                # curvature. Resolved ascent and invalid metrics still fail.
                normalized=torch.cat((update[:,ids,:3]/scene.length,update[:,ids,3:]),-1)
                null=normalized.abs().amax((1,2))<=64*torch.finfo(update.dtype).eps
                repaired=null&torch.isfinite(numerator)&torch.isfinite(denominator)&(numerator<0)&(denominator>=0)
                good=good|repaired
            floor = denominator.clamp_min(torch.finfo(update.dtype).tiny)
            with torch.no_grad():
                ratio = numerator / floor
                scale = torch.where(denominator > 0, ratio, 1.).clamp(0., 1.)
                scale = torch.where(good, scale, 0.)
            if live:
                # Only the uncapped positive ray has a smooth, nonconstant
                # scale. Leave rejected and saturated components masked.
                interior = good & (denominator > 0) & (numerator > 0) & (numerator < floor)
                live_scale = torch.where(interior, numerator, 0.) / torch.where(interior, floor, 1.)
                scale = torch.where(interior, scale + (live_scale - live_scale.detach()), scale)
            scales[:,ids]=scale[:,None];valid&=good
            if getattr(scene,'metadata',{}).get('compact_numerical_diagnostics',False):
                details.append({'owners':len(ids),'values_omitted':True})
            else:
                details.append({'owners':len(ids),'linear_descent':numerator.detach().cpu().tolist(),
                                'metric_curvature':denominator.detach().cpu().tolist(),'scale':scale.detach().cpu().tolist(),
                                'valid':good.cpu().tolist()})
            if getattr(scene,'metadata',{}).get('repair_metric_ray_roundoff',False):
                details[-1]['roundoff_null_repaired']=(repaired.detach() if getattr(scene,'compiled_response_kernels',False)
                                                         else repaired.cpu().tolist())
    return update*scales[...,None],valid,details
