"""Strain-conditioned learned support with an independently trained payload displacement."""

import torch

from .data import State
from .shell_payload_support import ShellPayloadSupport, witness_features
from .shell_contact_stability import _box_is_held, box_sheet_gap


class ShellPayloadStrainTransport(ShellPayloadSupport):
    schema = 'shell_payload_strain_transport_v5'

    def __init__(self):
        super().__init__(coupled=True, payload_transport=True, strain_conditioned=True)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        if checkpoint.get('schema') != cls.schema:
            raise ValueError('Expected a strain-conditioned shell and payload transport checkpoint')
        head = cls()
        head.load_state_dict(checkpoint['model'], strict=True)
        return head


def retry_loaded_transport(head, scene, start, trial, rates, contacts, dt):
    """Use the learned relative rate against the shell patch carried by the main proposal."""
    if len(start.x) != 1:
        return trial, rates
    owner, _, _, _, up = scene.pinned_shell_box
    if _box_is_held(scene, start, contacts.rigid, owner):
        return trial, rates
    packet = witness_features(scene, start, dt, with_strain=True)
    feature, gap, surface_rate, tangent, vertical, spin, tilt, loaded = packet
    patch_speed = (surface_rate @ up).abs()
    speed = torch.maximum(patch_speed, start.v[:, owner].norm(dim=-1))
    if not bool((loaded & (speed <= .060)).all()):
        return trial, rates

    radius = 2. * scene.pinned_shell_box_allowance
    end_gaps, _, _, _ = box_sheet_gap(scene, trial, witnesses=True)
    end_gap = end_gaps.amin(-1)
    # The incoming and proposed geometry must both show nearby support.
    # A newly separating or deeply penetrating patch uses the main solver.
    if not bool(((end_gaps <= 1.75 * radius).sum(-1) >= 2).all()
                & ((end_gap - gap).abs() <= .65 * radius).all()):
        return trial, rates
    prediction = head(feature, gap, tangent, vertical, spin, tilt, radius)
    _, normal_rate, _, predicted_gap, _, _ = prediction
    # On sustained support the learned relative transport is bounded by
    # the incoming speed and the remaining compression around the witness.
    relative_allowance = .005 + .35 * vertical.abs()
    gap_change = (predicted_gap - gap).clamp(-dt * relative_allowance, dt * relative_allowance)
    desired_gap = (gap + gap_change).clamp(min=-scene.pinned_shell_box_allowance, max=radius)
    step = (desired_gap - end_gap).clamp(-.055 * dt, .055 * dt)
    if not bool((step.abs() > 1e-7).all()):
        return trial, rates
    ids = scene.triangles.new_tensor([owner])
    corrected = trial.x[:, owner] + step[:, None] * up
    pose = State(trial.x.index_copy(1, ids, corrected[:, None]), trial.q, trial.v, trial.omega, trial.history)
    repaired_gap = end_gaps + step[:, None]
    if not bool(((repaired_gap.amin(-1) >= -scene.pinned_shell_box_allowance)
                & ((repaired_gap <= 1.75 * radius).sum(-1) >= 2)
                & scene.geometry_oracle.motion(start, pose)[0]).all()):
        return trial, rates
    old_linear = rates[:, owner, :3]
    target_normal = (surface_rate @ up) + normal_rate.clamp(-relative_allowance, relative_allowance)
    linear = old_linear + (target_normal - old_linear @ up)[:, None] * up
    body_rate = torch.cat((linear, rates[:, owner, 3:]), -1)
    return pose, rates.index_copy(1, ids, body_rate[:, None])
