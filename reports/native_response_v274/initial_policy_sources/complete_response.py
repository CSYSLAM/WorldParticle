"""Protect finite-budget accuracy where the physical coarse space is complete."""
import torch


def complete_mask(scene,coarse,gain):
    if gain.ndim!=2 or gain.shape[1]!=scene.n:raise ValueError('Per-entity coarse gains required')
    if getattr(coarse,'packed',False):
        mask=coarse.complete[coarse.layout.labels][None].expand_as(gain)
    else:
        if len(coarse.ranks)!=len(scene.interaction_entities):raise ValueError('Matched coarse ranks and physical components required')
        mask=torch.zeros_like(gain,dtype=torch.bool)
        for ids,rank in zip(scene.interaction_entities,coarse.ranks):
            complete=rank>=scene.dof[ids].sum()
            mask=mask.index_copy(1,ids,complete[:,None].expand(-1,len(ids)))
    return mask&scene.movable[None]


def preserve_complete_response(scene,coarse,gain):
    """Map existing [0.5,1.5] gains to [1,1.5] on fully resolved spaces.

    With the current0.8 relaxation, a complete frozen quadratic block gets
    an effective0.8..1.2 Newton step. Four rounds leave at most0.2**4 of its
    initial linear residual. Incomplete coupling spaces retain the learned
    response. This is not a nonlinear/contact convergence guarantee.
    """
    return torch.where(complete_mask(scene,coarse,gain),.75+.5*gain,gain)
