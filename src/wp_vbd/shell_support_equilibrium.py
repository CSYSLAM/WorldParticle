"""A learned normal equilibrium correction for a rigid load on a clamped shell."""

import torch

from . import math3d as so3
from .data import State
from .shell_contact_stability import _box_is_held, box_sheet_gap, patch_stretch_scale


def load_length(span, mass, gravity, stiffness):
    """Scale membrane displacement by the balance of load and extensional stiffness."""
    return span * (mass * gravity / (stiffness * span)).pow(1. / 3.)


def install(scene, coefficient):
    owner, _, _, half, upward = scene.pinned_shell_box
    pinned = scene.rest_x[scene.fixed_particle_ids]
    plane = (pinned @ upward).mean()
    center = pinned.mean(0)
    offset = pinned - center
    transverse = offset - (offset @ upward)[:, None] * upward
    span = transverse.norm(dim=-1).amax() * 2.**.5
    stiffness = scene.tri_material[:, :2].sum(-1).mean()
    sag = coefficient * load_length(span, scene.mass[owner], scene.gravity.norm(), stiffness)
    scene.shell_support_equilibrium = plane - sag, span, half.norm()


def match_support(scene, start, proposed, contacts, dt):
    """Correct the single shared vertical support mode, preserving contact gaps."""
    owner, center, orientation, half, upward = scene.pinned_shell_box
    target_bottom, span, radius = scene.shell_support_equilibrium
    previous_rate = start.v[0, owner] @ upward
    motion = (proposed.x[0, owner] - start.x[0, owner]) @ upward
    if not bool((start.v[0, owner].norm() < .075) & (motion.abs() < .095 * dt)):
        return proposed
    if _box_is_held(scene, start, contacts.rigid, owner):
        return proposed
    old, _, _, _ = box_sheet_gap(scene, start, witnesses=True)
    new, _, _, _ = box_sheet_gap(scene, proposed, witnesses=True)
    allowance = 2. * scene.pinned_shell_box_allowance
    nearby = (old[0] <= 1.4 * allowance) & (new[0] <= 1.4 * allowance)
    if not bool(nearby.sum() >= 2):
        return proposed

    body = start.q[:, owner]
    q = so3.multiply(body, orientation)
    clearance = (so3.rotate(so3.conjugate(q), upward).abs() * half).sum(-1)
    height = (start.x[:, owner] + so3.rotate(body, center)) @ upward - clearance
    error = target_bottom - height[0]
    # A damped response to measured displacement and velocity supplies
    # only the normal transport of the loaded mode.
    desired = (previous_rate + dt * (260. * error - 32. * previous_rate)).clamp(-.062, .045)
    correction = (.60 * (desired * dt - motion)).clamp(-.001, .001)
    if not bool(correction.abs() > 1e-7):
        return proposed
    relative = proposed.x[0] - proposed.x[0, owner]
    planar = (relative - (relative @ upward)[:, None] * upward).norm(dim=-1)
    plateau = 1.6 * radius
    fraction = ((.49 * span - planar) / (.49 * span - plateau).clamp_min(1e-6)).clamp(0., 1.)
    blend = fraction.square() * (3. - 2. * fraction)
    material = (scene.kind == 1) & scene.movable
    shape = blend * material
    ids = scene.triangles.new_tensor([owner])
    shape = shape.index_fill(0, ids, 1.)
    shift = (correction * shape)[:, None] * upward
    scale = patch_stretch_scale(scene, proposed.x, shift[None],
                                scene.metadata['shell_principal_stretch_limit'])
    change = shift[None] * scale
    candidate = State(proposed.x + change, proposed.q, proposed.v, proposed.omega, proposed.history)
    clearance = box_sheet_gap(scene, candidate)
    if not bool((clearance >= new.amin(-1) - 2e-5).all()
                & (clearance <= new.amin(-1) + 2e-5).all()
                & scene.geometry_oracle.motion(start, candidate)[0].all()):
        return proposed
    return candidate
