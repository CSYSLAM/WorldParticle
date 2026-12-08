"""A contact-conditioned rigid residual on the shared spatial latent."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .inertial_motion_readout import limit_vector


class RigidContactReadout(nn.Module):
    def __init__(self, width, *, interval_transition=None):
        super().__init__()
        self.coefficients = nn.Linear(width, 24)
        nn.init.zeros_(self.coefficients.weight)
        nn.init.zeros_(self.coefficients.bias)
        self.interval_transition = interval_transition
        self.receiving_shell_calls = 0
        if interval_transition is not None:
            short, long = interval_transition
            if not 0 < short < long or not math.isfinite(long):
                raise ValueError('Positive ordered rigid readout transition times required')
            self.long_interval_coefficients = nn.Linear(width, 24)

    def coefficients_at(self, latent, dt):
        transition = self.interval_transition
        if transition is None or dt <= transition[0]:
            return self.coefficients(latent)
        if dt >= transition[1]:
            return self.long_interval_coefficients(latent)
        amount = (dt - transition[0]) / (transition[1] - transition[0])
        # Interpolate the small readout, then evaluate one linear map on the
        # existing shared latent. Both validated interval endpoints stay exact.
        longer = self.long_interval_coefficients
        weight = torch.lerp(self.coefficients.weight, longer.weight, amount)
        bias = torch.lerp(self.coefficients.bias, longer.bias, amount)
        return F.linear(latent, weight, bias)

    def forward(self, scene, latent, features, dt, *, start=None):
        polar, axial = features.polar, features.axial
        # The first basis vector is the first-order residual. In the absence
        # of a contact load, free-flight belongs to the inertial carrier.
        active = ((polar[..., 0, :].norm(dim=-1) + axial[..., 0, :].norm(dim=-1)) > 1e-9)
        active = active & scene.movable[None]
        if scene.metadata.get('contract') == 'elastic_surface_joint_contact_v38':
            active = active & scene.body[None]
        polar = polar / polar.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        axial = axial / axial.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        coefficients = self.coefficients_at(latent, dt)
        receiving = getattr(self, 'receiving_shell_readout', None)
        if receiving is not None:
            from .shell_contact_stability import shell_receives_free_payload

            if start is None or len(start.x) != 1:
                raise ValueError('Receiving-shell routing requires one accepted physical state')
            owner = scene.metadata['receiving_shell_readout_owner']
            if shell_receives_free_payload(scene, start, scene.candidates, owner):
                fitted = receiving.coefficients_at(latent[:, owner:owner + 1], dt)
                coefficients = coefficients.index_copy(1, scene.kind.new_tensor([owner], dtype=torch.long), fitted)
                self.receiving_shell_calls += 1
        coeff = coefficients.tanh().to(polar).unflatten(-1, (2, 12))
        translation = (coeff[..., :6, None] * polar[:, :, None]).sum(-2)
        rotation = (coeff[..., 6:, None] * axial[:, :, None]).sum(-2)
        linear_limit = .35 * .003 * scene.length * (180 * dt)
        angular_limit = .35 * .025 * (180 * dt)
        translation = limit_vector(translation, torch.ones_like(translation[..., :1])) * linear_limit
        rotation = limit_vector(rotation, torch.ones_like(rotation[..., :1])) * angular_limit
        fields = torch.cat((translation, rotation), -1) * active[..., None, None]
        return fields[..., 0, :], fields[..., 1, :] / dt
