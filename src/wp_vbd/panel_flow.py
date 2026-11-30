"""Learned short-horizon motion of the free surface of a lifted sheet."""
import torch
from torch import nn


def describe(rest, position, velocity, rest_grasp, grasp, grasp_velocity, up):
    """Express current material motion in a gravity-aligned grasp frame."""
    centered = rest - rest.mean(-2, keepdim=True)
    radius = centered.square().sum(-1).mean(-1).sqrt()[..., None, None].clamp_min(1e-6)
    axis = rest.mean(-2, keepdim=True) - rest_grasp
    axis = nn.functional.normalize(axis - (axis * up).sum(-1, keepdim=True) * up, dim=-1)
    up = up.expand_as(axis)
    frame = torch.cat((axis, torch.linalg.cross(up, axis), up), -2).transpose(-1, -2)
    shape = (position - grasp) @ frame / radius
    material = ((rest - rest_grasp) @ frame / radius).expand_as(shape)
    speed = (velocity - grasp_velocity) @ frame
    center = shape.mean(-2, keepdim=True)
    spread = (shape - center).square().mean(-2, keepdim=True)
    context = torch.cat((center, spread), -1).expand(*shape.shape[:-1], 6)
    return torch.cat((shape, material, speed, context, material.norm(dim=-1, keepdim=True)), -1), frame


class PanelFlow(nn.Sequential):
    def __init__(self, bulk_motion=None):
        super().__init__(nn.Linear(16, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 3))
        self.bulk_motion = bulk_motion

    def correction(self, scene, seed, start, dt, contact, ids, delta, kick, seed_velocity, fraction):
        """Blend a coherent surface flow before the existing contact filter."""
        from .actuated_response import actuated_nodes
        from .surface_dynamics_decoder import SurfaceDynamicsDecoder
        from .surface_residual_activation import suspended_grasp_confidence

        candidates = getattr(scene, 'candidates', None)
        grouping = getattr(scene, '_surface_residual_object_groups_scaled', None)
        if (contact is None or 'soft_rows' not in contact or grouping is None
                or grouping[2] != 1 or not hasattr(candidates, 'soft')):
            return delta, kick

        row, ports = contact['soft_rows'], candidates.soft.ports
        driven = actuated_nodes(scene)[ports.ids[:, 0]]
        weight = row['normal_load'].clamp_min(0) * driven[None]
        if 'force_eligible' in row:
            weight = weight * row['force_eligible']
        participation = ports.weights[:, 1] * (ports.owners >= 0) * (scene.kind[ports.ids] == 1)
        support = start.x.new_zeros(len(start.x), scene.n).index_add(
            1, ports.ids.flatten(), (weight[..., None] * participation).flatten(1, 2))[:, ids]
        support = support / support.sum(1, keepdim=True).clamp_min(1e-12)

        def center(field):
            return (field * support[..., None]).sum(1, keepdim=True)

        rest = scene.rest_x[None, ids]
        position, velocity = start.x[:, ids], start.v[:, ids]
        rest_grasp, grasp, grasp_velocity = center(rest), center(position), center(velocity)
        gravity = scene.gravity.to(position).reshape(-1, 3).mean(0)
        up = -nn.functional.normalize(gravity, dim=-1)
        # The initially folded corner can already be above the rest panel.
        # Measure support height from the panel level, independent of that fold.
        anchor_rise = ((grasp - rest.mean(1, keepdim=True)) * up).sum(-1, keepdim=True) / grouping[3][0]
        onset = ((anchor_rise - 3.94) / .09).clamp(0, 1)
        onset = onset.square() * (3 - 2 * onset)
        supported = suspended_grasp_confidence(scene, contact, ids, start.x, lift_ratio=.25)
        protected, near = SurfaceDynamicsDecoder.contact_neighborhood(
            scene, seed, contact, ids, 2, outer_ring=True, minimum_depth=-.003)
        free = (~near).to(position) + .25 * (near & ~protected).to(position)
        blend = fraction * onset * supported * free[..., None]

        chart, frame = describe(rest.float(), position.float(), velocity.float(),
                                rest_grasp.float(), grasp.float(), grasp_velocity.float(), up.float())
        target = (self(chart) @ frame.transpose(-1, -2)).to(position)
        if self.bulk_motion is not None:
            horizon, restoring, damping = self.bulk_motion

            def horizontal(vector):
                return vector - (vector * up).sum(-1, keepdim=True) * up

            offset = position.mean(1, keepdim=True) - grasp
            bulk_speed = horizontal(velocity.mean(1, keepdim=True) - grasp_velocity)
            frequency_squared = gravity.norm() / offset.norm(dim=-1, keepdim=True).clamp_min(.03)
            drift = bulk_speed - .5 * horizon * (restoring * frequency_squared * horizontal(offset)
                                                 + damping * bulk_speed)
            target = target + drift - horizontal(target.mean(1, keepdim=True))
        target = target + grasp_velocity
        correction = target - seed_velocity[:, ids, :3]
        correction = correction * (.75 / correction.norm(dim=-1, keepdim=True).clamp_min(.75))
        old_delta, old_kick = delta[:, ids], kick[:, ids]
        new_delta = torch.cat((torch.lerp(old_delta[..., :3], dt * correction, blend), old_delta[..., 3:]), -1)
        new_kick = torch.cat((torch.lerp(old_kick[..., :3], correction, blend), old_kick[..., 3:]), -1)
        return delta.index_copy(1, ids, new_delta), kick.index_copy(1, ids, new_kick)
