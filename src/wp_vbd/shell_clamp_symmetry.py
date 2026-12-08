"""Bound premature asymmetric motion under a symmetric prescribed clamp drive."""

import torch


class ClampHalfTurn:
    def __init__(self, chart, faces):
        self.chart = chart
        self.midpoint = chart.rest.mean((1, 2))[:, None, None]
        self.sign = chart.rest.new_tensor([-1., -1., 1.])[:, None, None]
        self.width = chart.rest[:, 0].diff(dim=-1).norm(dim=0).sum().clamp_min(1e-6)
        mirror = chart.order.flip(0)[chart.inverse]

        def canonical(triangles):
            first, middle, last = triangles.sort(dim=-1).values.unbind(-1)
            return ((first * chart.count + middle) * chart.count + last).sort().values

        if not torch.equal(canonical(faces), canonical(mirror[faces])):
            raise ValueError('The clamped shell triangles must preserve a half-turn about the rest normal')
        if not torch.equal(chart.movable, chart.movable[mirror]):
            raise ValueError('The half-turn must preserve all prescribed particles')
        rest_error = (chart.rest - self.pose_partner(chart.rest)).abs().max()
        if float(rest_error) > 1e-6:
            raise ValueError('The rest geometry must preserve the clamped shell half-turn')

    def pose_partner(self, pose):
        return self.midpoint + (pose - self.midpoint).flip((-2, -1)) * self.sign

    def correction(self, command, proposed, terminal, release):
        # Motion of the clamps determines the admissible startup phase.
        # Applying the symmetry after asymmetric load develops can suppress
        # a real buckling mode, so fade it with the observed deformation.
        clamps = [0, -1]
        command_error = (command - self.pose_partner(command))[:, :, clamps].abs().amax((1, 2, 3))
        displacement = (command - self.chart.rest)[:, :, clamps].norm(dim=1).square().mean(-1).sqrt()
        amplitude = displacement.amax(-1) / self.width
        authority = ((release - amplitude) / .035).clamp(0., 1.) * (command_error <= 2e-6)
        authority = authority[:, None, None, None] * self.chart.mobile_grid

        def limit_odd(field, partner, tolerance):
            residual = .5 * (field - partner)
            rms = residual.square().sum(1, keepdim=True).mean((2, 3), keepdim=True).sqrt()
            excess = 1. - (tolerance / rms.clamp_min(1e-12)).clamp_max(1.)
            return -residual * excess * authority

        return (limit_odd(proposed, self.pose_partner(proposed), .00015),
                limit_odd(terminal, terminal.flip((-2, -1)) * self.sign, .009))
