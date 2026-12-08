"""Run the small contact projection loop in one CUDA launch."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['size'])
def _solve(gram, target, result, size, tile: tl.constexpr, iterations: tl.constexpr):
    batch = tl.program_id(0)
    index = tl.arange(0, tile)
    present = index < size
    matrix_offset = (batch * size + index[:, None]) * size + index[None, :]
    matrix = tl.load(gram + matrix_offset, present[:, None] & present[None, :], other=0)
    rhs = tl.load(target + batch * size + index, present, other=0)
    step = 1. / tl.maximum(1., tl.max(tl.sum(tl.abs(matrix), axis=1), axis=0))
    multiplier = tl.full((tile,), 0, rhs.dtype)
    extrapolated = multiplier
    for iteration in tl.range(iterations, loop_unroll_factor=1):
        gradient = rhs - tl.sum(matrix * extrapolated[None, :], axis=1)
        proposal = tl.maximum(0., extrapolated + step * gradient)
        # The eager implementation multiplies by a host double.
        momentum = iteration.to(tl.float64) / (iteration + 3).to(tl.float64)
        extrapolated = proposal + momentum.to(rhs.dtype) * (proposal - multiplier)
        multiplier = proposal
    tl.store(result + batch * size + index, multiplier, present)


def solve(gram, target, iterations):
    size = target.shape[1]
    result = torch.empty_like(target, memory_format=torch.contiguous_format)
    _solve[(target.shape[0],)](
        gram.contiguous(), target.contiguous(), result,
        size, triton.next_power_of_2(size), iterations,
        num_warps=4, enable_fp_fusion=False,
    )
    return result
