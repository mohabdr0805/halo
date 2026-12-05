"""relu2 (``relu(x) ** 2``) of the Nemotron-H MLPs in one launch each way."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from transformers.activations import ReLUSquaredActivation

from halo.kernels.fused_glu import fused_glu_enabled

_BLOCK = 1024


@triton.jit
def _relu2_tile(x_ptr, grad_ptr, out_ptr, offs, mask, BACKWARD: tl.constexpr):
    # In fp32, where a product of two bf16 values is exact; zero at x <= 0 whatever the gradient, as torch's threshold.
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    out = 2.0 * x * tl.load(grad_ptr + offs, mask=mask).to(tl.float32) if BACKWARD else x * x
    tl.store(out_ptr + offs, tl.where(x <= 0.0, 0.0, out), mask=mask)


# Only the last program needs predicates. Without them on the main path the loads and stores vectorize even though
# the kernel doesn't specialize on the changing receive size.
@triton.jit(do_not_specialize=["size"])
def _relu2_kernel(x_ptr, grad_ptr, out_ptr, size, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if pid == tl.num_programs(0) - 1:
        _relu2_tile(x_ptr, grad_ptr, out_ptr, offs, offs < size, BACKWARD)
    else:
        _relu2_tile(x_ptr, grad_ptr, out_ptr, offs, None, BACKWARD)


def _launch(x: torch.Tensor, grad: torch.Tensor | None = None) -> torch.Tensor:
    out = torch.empty_like(x)
    size = x.numel()
    if size:
        grad_arg = x if grad is None else grad.contiguous()
        _relu2_kernel[(triton.cdiv(size, _BLOCK),)](x, grad_arg, out, size, BACKWARD=grad is not None, BLOCK=_BLOCK)
    return out


class _Relu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ctx.save_for_backward(x)
        return _launch(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return _launch(*ctx.saved_tensors, grad)


class Relu2(ReLUSquaredActivation):
    """Bit for bit the stock module in the input's dtype. Under autocast that one squares in fp32, and the projection
    reading it casts the result back to these bits."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and fused_glu_enabled():
            return _Relu2.apply(x)
        return super().forward(x)
