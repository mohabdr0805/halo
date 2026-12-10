"""The router's fp32 logits ``x W^T``, whose input gradient reads only the experts routing picked."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fused_glu import fused_glu_enabled

# Best of 512 and 1024 on H200 at 8k and 49k tokens, hidden 2688.
_BH = 1024
# Under this many tokens the Function and the launch from the autograd thread cost the host more than the kernel saves
# the GPU: on H200 at hidden 2688 a routing step loses 0.13 ms at 4k tokens and gains 0.07 ms at 8k.
_MIN_TOKENS = 8192


@triton.jit
def _dx_kernel(g_ptr, idx_ptr, w_ptr, dx_ptr, H: tl.constexpr, E: tl.constexpr, K: tl.constexpr, BH: tl.constexpr):
    # dx[t] = g[t] W from the picked entries of g[t]; a row with a nonzero entry anywhere else takes them all, so the
    # result never depends on the picks
    t = tl.program_id(0).to(tl.int64)
    rh = tl.program_id(1) * BH + tl.arange(0, BH)
    m = rh < H
    re = tl.arange(0, E)
    rest = tl.load(g_ptr + t * E + re)
    acc = tl.zeros((BH,), dtype=tl.float32)
    for j in tl.static_range(K):
        e = tl.load(idx_ptr + t * K + j)
        hit = re == e
        gv = tl.sum(tl.where(hit, rest, 0.0), axis=0)
        rest = tl.where(hit, 0.0, rest)
        acc += gv * tl.load(w_ptr + e * H + rh, mask=m & (e >= 0) & (e < E), other=0.0)
    if tl.max(tl.abs(rest), axis=0) > 0:
        acc = tl.zeros((BH,), dtype=tl.float32)
        for c in range(E):
            acc += tl.load(g_ptr + t * E + c) * tl.load(w_ptr + c * H + rh, mask=m, other=0.0)
    tl.store(dx_ptr + t * H + rh, acc, mask=m)


class RouterPicks:
    """What the caller hands back once routing has run: ``idx``, the ``[tokens, top_k]`` experts each token reads."""

    idx: torch.Tensor | None = None


def _picked_dx(g: torch.Tensor, w: torch.Tensor, idx: torch.Tensor | None) -> torch.Tensor:
    tokens, experts = g.shape
    usable = (
        idx is not None
        and g.is_cuda
        and tokens > 0
        and idx.dim() == 2
        and idx.shape[0] == tokens
        and idx.device == g.device
        and experts > 0
        and experts & (experts - 1) == 0
        and g.dtype == w.dtype == torch.float32
    )
    if not usable:
        return g @ w
    idx = idx.contiguous()
    dx = torch.empty(tokens, w.shape[1], device=g.device, dtype=g.dtype)
    grid = (tokens, triton.cdiv(w.shape[1], _BH))
    _dx_kernel[grid](g, idx, w, dx, H=w.shape[1], E=experts, K=idx.shape[1], BH=_BH)
    return dx


class _RouterLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, picks: RouterPicks) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        ctx.picks = picks
        return F.linear(x, w)

    @staticmethod
    @once_differentiable
    def backward(ctx, g: torch.Tensor):
        x, w = ctx.saved_tensors
        g = g.contiguous()
        dx = _picked_dx(g, w.contiguous(), ctx.picks.idx) if ctx.needs_input_grad[0] else None
        dw = g.t() @ x if ctx.needs_input_grad[1] else None
        return dx, dw, None


def router_linear(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, RouterPicks]:
    """``F.linear(x, w)``, and the picks to fill with the routed experts. When only a sigmoid gathered at those experts
    reads the logits, the other entries of their gradient are zero and ``dx`` skips their rows of ``w``; ``dw`` is
    torch's."""
    picks = RouterPicks()
    # Under autocast the logits and their gradient leave the weights' dtype, which the backward's products assume.
    if not (x.is_cuda and x.dim() == 2 and fused_glu_enabled()) or x.shape[0] < _MIN_TOKENS:
        return F.linear(x, w), picks
    if torch.is_autocast_enabled("cuda"):
        return F.linear(x, w), picks
    return _RouterLinear.apply(x, w, picks), picks
