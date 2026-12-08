"""Restore ideal mimic coordinates after a Float32 native-state round trip.

The correction is limited by source precision and scene size. Material
particles, velocities, forces and physical acceptance rules are unchanged.
"""
import math

import torch

from . import math3d as so3
from .mimic_constraint import rows, retract


@torch.no_grad()
def project(scene, state, *, keep_feasible=False):
    spec=getattr(scene,'mimic_spec',None)
    if spec is None or not spec.pairs.numel():return state, None
    before=rows(scene,state)
    if keep_feasible:
        valid, feasible = torch.stack((before.valid.all(), (before.value.abs() <= 1e-9).all())).tolist()
        if not valid:raise ValueError('Invalid native mimic chart')
        if feasible:return state, None
    elif not bool(before.valid.all()):
        raise ValueError('Invalid native mimic chart')
    corrected,valid=retract(scene,state)
    translation=(corrected.x-state.x).norm(dim=-1)
    angles=so3.log(so3.multiply(corrected.q,so3.conjugate(state.q))).norm(dim=-1)
    (valid, translation, rotation, surface_travel, magnitude, error_before, error_after) = torch.stack((
        valid.all().to(dtype=translation.dtype), translation.amax(), angles.amax(),
        (translation+scene.body_radius*angles).amax(), state.x.abs().amax(),
        before.value.abs().amax(), rows(scene,corrected).value.abs().amax(),
    )).tolist()
    epsilon=torch.finfo(torch.float32).eps
    position_scale=max(1.,magnitude)
    position_bound=min(8*epsilon*position_scale,1e-5*float(scene.length))
    # Coordinate rounding can amplify into angle corrections through a
    # short joint lever. Bound their physical surface travel as well.
    angular_bound=1e-4
    if not valid or not math.isfinite(translation) or not math.isfinite(rotation):
        raise ValueError('Native mimic roundoff projection failed')
    if surface_travel>position_bound or rotation>angular_bound:
        raise ValueError('Native mimic violation exceeds the Float32 roundoff bound')
    return corrected,dict(maximum_position_correction=translation,maximum_angular_correction=rotation,maximum_surface_travel=surface_travel,
                          position_bound=position_bound,angular_bound=angular_bound,
                          maximum_constraint_error_before=error_before,maximum_constraint_error_after=error_after)
