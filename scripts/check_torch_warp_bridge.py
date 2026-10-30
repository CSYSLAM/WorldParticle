"""Check real CUDA memory sharing, stream ownership, and an explicit AD bridge.

The differentiable probe kernel below is independent of Newton's VBD kernels.
Passing this probe does not establish differentiability of VBD, residuals, or DAT.
"""

import argparse
import json
from pathlib import Path

import torch
import warp as wp


ROOT = Path(__file__).resolve().parents[1]


@wp.kernel
def polynomial(x: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    y[i] = 2.0 * x[i] + 0.5 * x[i] * x[i]


class WarpPolynomial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if x.dtype != torch.float32 or not x.is_cuda or not x.is_contiguous():
            raise ValueError("Bridge probe requires contiguous CUDA float32 input")
        y = torch.empty_like(x)
        ctx.owners = (x, y)
        ctx.x_wp = wp.from_torch(x.detach(), requires_grad=True)
        ctx.y_wp = wp.from_torch(y, requires_grad=True)
        ctx.tape = wp.Tape()
        stream = wp.stream_from_torch(torch.cuda.current_stream(x.device))
        with wp.ScopedStream(stream), ctx.tape:
            wp.launch(polynomial, dim=x.numel(), inputs=[ctx.x_wp], outputs=[ctx.y_wp])
        return y

    @staticmethod
    def backward(ctx, grad_output):
        gradient = grad_output.contiguous()
        stream = wp.stream_from_torch(torch.cuda.current_stream(gradient.device))
        with wp.ScopedStream(stream):
            ctx.tape.backward(grads={ctx.y_wp: wp.from_torch(gradient)})
            # Return Torch-owned storage before Tape/array owners leave scope.
            return wp.to_torch(ctx.x_wp.grad).clone()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/p0_torch_warp_bridge.json")
    args = parser.parse_args()
    wp.config.kernel_cache_dir = str(ROOT / ".local/p0/warp-cache")
    wp.init()
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        raise RuntimeError("CUDA must be available in both Torch and Warp")
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        x = torch.linspace(-0.5, 0.5, 8, device="cuda:0", requires_grad=True)
        wrapped = wp.from_torch(x)
        roundtrip = wp.to_torch(wrapped)
        pointer_equal = x.data_ptr() == wrapped.ptr == roundtrip.data_ptr()
        y = WarpPolynomial.apply(x)
        y.sum().backward()
        forward_error = float((y - (2*x + 0.5*x*x)).abs().max())
        gradient_error = float((x.grad - (2+x)).abs().max())
        epsilon = 1e-3
        finite_difference_errors = []
        for index in (0, 3, 7):
            plus, minus = x.detach().clone(), x.detach().clone()
            plus[index] += epsilon
            minus[index] -= epsilon
            fd = (WarpPolynomial.apply(plus).sum() - WarpPolynomial.apply(minus).sum()) / (2*epsilon)
            finite_difference_errors.append(float((fd - x.grad[index]).abs()))
    stream.synchronize()
    passed = pointer_equal and forward_error < 1e-6 and gradient_error < 1e-6 and max(finite_difference_errors) < 1e-3
    report = {
        "status": "PASS" if passed else "FAIL",
        "torch_version": torch.__version__, "warp_version": wp.__version__,
        "device": "cuda:0", "dtype": "float32", "nondefault_torch_stream": True,
        "same_storage_pointer": pointer_equal, "forward_max_abs_error": forward_error,
        "gradient_max_abs_error": gradient_error,
        "finite_difference_epsilon": epsilon,
        "finite_difference_errors": finite_difference_errors,
        "ownership": "Torch owns input/output; ctx retains owners and Warp views through backward; returned gradient is cloned into Torch storage.",
        "synchronization": "Forward and backward explicitly use the corresponding current Torch CUDA stream. The nondefault stream is synchronized before reporting.",
        "limits": ["Newton VBD modules disable backward; this test does not differentiate them.", "DAT derivatives, contact active-set transitions, block solves, and residual derivatives remain unverified.", "Cross-device copies, arbitrary strides, concurrent multi-stream mutation, and mixed precision are outside this probe."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
