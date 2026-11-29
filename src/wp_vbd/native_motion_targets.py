"""Training observations at the learner's time scale, never runtime state repair.

Positions remain the exact saved native positions. Only loss velocity labels
are reconstructed by a local quadratic fit; teacher microstep-end velocities
can contain contact oscillations that have almost no observable transport.
"""
import numpy as np
import torch

from . import math3d as so3


def motion_targets(arrays,body_com,radius):
    if not isinstance(radius,int) or not 1<=radius<=6:
        raise ValueError('Use a local observation radius of 1..6 saved intervals')
    times=np.asarray(arrays['physical_time'],dtype=np.float64)
    count=len(times);width=2*radius+1
    if count<width or not np.isfinite(times).all() or not np.all(np.diff(times)>0):
        raise ValueError('Finite increasing observations and a full fit window required')
    particle=torch.as_tensor(np.asarray(arrays['particle_position'],dtype=np.float64))
    pose=torch.as_tensor(np.asarray(arrays['body_pose'],dtype=np.float64))
    com=torch.as_tensor(np.asarray(body_com,dtype=np.float64))
    q=so3.normalize(pose[...,3:])
    center=pose[...,:3]+so3.rotate(q,com)
    particle_v=torch.empty_like(particle);body_v=torch.empty_like(center);omega=torch.empty_like(center)
    for i in range(count):
        begin=min(max(i-radius,0),count-width);end=begin+width
        delta=times[begin:end]-times[i]
        # Normalize before fitting so small physical dt does not condition
        # the polynomial system poorly. One-sided boundary fits retain
        # constant acceleration exactly, like centered interior fits.
        scale=max(abs(delta).max(),1e-12);u=delta/scale
        design=np.stack((np.ones_like(u),u,u*u),axis=-1)
        weight=torch.from_numpy(np.linalg.pinv(design)[1]/scale)
        def derivative(value):
            # Subtract the center to avoid cancellation under translations.
            return torch.einsum('t,tbc->bc',weight,value[begin:end]-value[i])
        particle_v[i]=derivative(particle)
        body_v[i]=derivative(center)
        relative=so3.multiply(q[begin:end],so3.conjugate(q[i]))
        # World-frame angular velocity; log handles quaternion sign gauges.
        omega[i]=torch.einsum('t,tbc->bc',weight,so3.log(relative))
    values=dict(particle_velocity=particle_v.numpy(),
        body_velocity=torch.cat((body_v,omega),-1).numpy())
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError('Nonfinite coarse motion labels')
    return values
