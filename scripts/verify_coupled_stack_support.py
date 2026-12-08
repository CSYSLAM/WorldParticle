"""Check the resting fixed point and damping of the coupled stack readout."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from wp_vbd.coupled_stack_support import CoupledStackSupport


@torch.no_grad()
def main():
    network = CoupledStackSupport().double().eval()
    # Deliberately bias both learned impulse channels. Neither may create
    # velocity or drift at rest, regardless of the fitted coefficients.
    network.response[-1].bias.copy_(torch.tensor([2., -2., .5, 1., 2., -1.]))
    x = torch.tensor([[[-.01, -.01, .0618], [.01, -.01, .0618],
                       [-.01, .01, .0618], [.01, .01, .0818]]], dtype=torch.float64)
    body = x.new_tensor([[0., 0., .0299]])
    q = x.new_tensor([[0., 0., 0., 1.]])
    zero = torch.zeros_like(body)
    up = x.new_tensor([[0., 0., 1.]])
    weights = x.new_full((1, 4), .25)
    gravity = -9.81 * up
    fraction = x.new_tensor([.15])
    initial = (x, torch.zeros_like(x), body, q, zero, zero)
    for material in ([1.79, 1.79, 1.10], [1.65, 1.97, 1.03]):
        geometry = (weights, x.new_full((1, 4), .002), gravity, x.new_tensor([material]),
                    fraction, zero, up, -.03 * up, .03 * up, up)
        state = initial
        for dt in (1 / 120, 1 / 180, 1 / 240) * 40:
            state = network(*state, *geometry, dt)[:6]
        for value, reference in zip(state, initial):
            torch.testing.assert_close(value, reference, atol=1e-12, rtol=0.)

        soft_speed = -.0015 * up[:, None].expand_as(x)
        cube_speed = -.0005 * up
        dt = 1 / 120
        _, soft_next, _, _, cube_next, _, impulses = network(
            x, soft_speed, body, q, cube_speed, zero, *geometry, dt)
        before = soft_speed.mean(1) - cube_speed
        after = soft_next.mean(1) - cube_next
        assert after.norm() < before.norm()
        total_delta = fraction * (soft_next - soft_speed).mean(1) + (1. - fraction) * (cube_next - cube_speed)
        torch.testing.assert_close(total_delta, dt * gravity + impulses[:, 1], atol=1e-12, rtol=0.)
    print('PASS: stationary stack and normal impulse exchange')


if __name__ == '__main__':
    main()
