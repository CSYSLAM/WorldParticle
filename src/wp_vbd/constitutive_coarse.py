"""Positive shared coarse response from the same cross-type latent field."""
import torch
from torch import nn


class ConstitutiveCoarseGain(nn.Module):
    """One invariant positive scalar per actual mobile interaction component.

    With Q^T H Q=I this scales QQ^T by a positive scalar, preserving the
    symmetric positive inverse and exact zero-residual root. It gives a
    complete six-DOF physical coarse space a learnable finite-budget response.
    The same head is used for particles, bodies and rods.
    """
    def __init__(self,width=32):
        super().__init__();self.readout=nn.Linear(width,1)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)

    def forward(self,scene,latent):
        gain=latent.new_ones(*latent.shape[:2])
        for ids in scene.interaction_entities:
            mobile=scene.movable[ids]
            pooled=(latent[:,ids]*mobile[None,:,None]).sum(1)/mobile.sum().clamp_min(1)
            scalar=1+.5*self.readout(pooled).tanh()
            gain=gain.index_copy(1,ids,scalar.expand(-1,len(ids)))
        return gain
