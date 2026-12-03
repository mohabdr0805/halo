"""Triton kernels for the two ends of the Mamba-2 chunked scan (SSD), forward and backward: the scan's input
``x = hidden * dt`` read from the mixer's own dtype, and its output ``y + D * hidden``. Eager, the fp32 copy of
``hidden``, the two products and the sum are four round trips of ``[tokens, heads * head_dim]`` fp32 through memory
per pass, and eight in the backward. The same fp32 products and sums, one rounding to the input's dtype at the end as
the eager cast's backward does, and each program owns its outputs: no atomic, and a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows per program (one head each) and warps.
_ROWS, _WARPS = 32, 4
DTYPES = (torch.float32, torch.bfloat16, torch.float16)


# The row stride takes no specialization, so a step of another length or a packed row compiles no new variant.
@triton.jit(do_not_specialize=["s_row"])
def _in_kernel(hs_ptr, dt_ptr, x_ptr, s_row, H: tl.constexpr, P: tl.constexpr, ROWS: tl.constexpr):
    # The scan input, hidden * dt.
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    h = tl.program_id(1)
    rp = tl.arange(0, P)
    hs = tl.load(hs_ptr + rows[:, None] * s_row + h * P + rp[None, :]).to(tl.float32)
    dt = tl.load(dt_ptr + rows * H + h)
    tl.store(x_ptr + (rows[:, None] * H + h) * P + rp[None, :], hs * dt[:, None])


@triton.jit(do_not_specialize=["s_row"])
def _out_kernel(y_ptr, hs_ptr, d_ptr, out_ptr, s_row, H: tl.constexpr, P: tl.constexpr, ROWS: tl.constexpr):
    # The output, y + D * hidden: a product of two bf16 is exact in fp32, so a fused multiply-add rounds the same.
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    h = tl.program_id(1)
    rp = tl.arange(0, P)
    offs = (rows[:, None] * H + h) * P + rp[None, :]
    hs = tl.load(hs_ptr + rows[:, None] * s_row + h * P + rp[None, :]).to(tl.float32)
    tl.store(out_ptr + offs, tl.load(y_ptr + offs) + tl.load(d_ptr + h) * hs)


@triton.jit(do_not_specialize=["s_row"])
def _bwd_kernel(
    dout_ptr, dx_ptr, hs_ptr, dt_ptr, d_ptr, dhs_ptr, ddt_ptr, dd_ptr, s_row,
    H: tl.constexpr, P: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # dhidden = dout * D + dx * dt, ddt[r, h] = <dx[r, h], hidden[r, h]>, and this program's rows of dD[h] =
    # <dout, hidden>, summed by the caller.
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    h = tl.program_id(1)
    rp = tl.arange(0, P)
    offs = (rows[:, None] * H + h) * P + rp[None, :]
    hs = tl.load(hs_ptr + rows[:, None] * s_row + h * P + rp[None, :]).to(tl.float32)
    dout = tl.load(dout_ptr + offs)
    dx = tl.load(dx_ptr + offs)
    dt = tl.load(dt_ptr + rows * H + h)
    tl.store(dhs_ptr + offs, (dout * tl.load(d_ptr + h) + dx * dt[:, None]).to(dhs_ptr.dtype.element_ty))
    tl.store(ddt_ptr + rows * H + h, tl.sum(dx * hs, axis=1))
    tl.store(dd_ptr + tl.program_id(0).to(tl.int64) * H + h, tl.sum(dout * hs))


def _rows(hidden: torch.Tensor) -> torch.Tensor:
    """``[rows, heads * head_dim]`` with each row dense, read in place through its stride when the mixer's slice
    allows."""
    flat = hidden.reshape(-1, hidden.shape[-2] * hidden.shape[-1])
    return flat if flat.stride(1) == 1 else flat.contiguous()


class _ScanIn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, dt, D):
        batch, length, heads, head_dim = hidden.shape
        rows = batch * length
        if rows % _ROWS or head_dim & (head_dim - 1) or dt.shape != (batch, length, heads) or D.shape != (heads,):
            raise ValueError(f"hidden {tuple(hidden.shape)} dt {tuple(dt.shape)} D {tuple(D.shape)}")
        flat, dt = _rows(hidden), dt.contiguous()
        x = torch.empty(batch, length, heads, head_dim, device=hidden.device, dtype=torch.float32)
        _in_kernel[(rows // _ROWS, heads)](
            flat, dt, x, flat.stride(0), H=heads, P=head_dim, ROWS=_ROWS, num_warps=_WARPS
        )
        ctx.save_for_backward(flat, dt, D)
        ctx.shape = hidden.shape
        # The residual D * hidden is never written: scan_out reads hidden itself, and hands its gradient back here.
        return x, x.new_empty(1).expand(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dx, dresidual):
        flat, dt, D = ctx.saved_tensors
        batch, length, heads, head_dim = ctx.shape
        rows = batch * length
        f32 = {"device": flat.device, "dtype": torch.float32}
        dx, dresidual = dx.contiguous(), dresidual.contiguous()
        dhidden = torch.empty(ctx.shape, device=flat.device, dtype=flat.dtype)
        ddt = torch.empty(batch, length, heads, **f32)
        dD = torch.empty(rows // _ROWS, heads, **f32)
        _bwd_kernel[(rows // _ROWS, heads)](
            dresidual, dx, flat, dt, D.float().contiguous(), dhidden, ddt, dD, flat.stride(0),
            H=heads, P=head_dim, ROWS=_ROWS, num_warps=_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        return dhidden, ddt, dD.sum(0).to(D.dtype)


class _ScanOut(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, residual, hidden, D, replay):
        if replay is not None:  # the output of a checkpoint's first pass
            return replay.view_as(y)
        batch, length, heads, head_dim = y.shape
        flat, y = _rows(hidden), y.contiguous()
        out = torch.empty_like(y)
        _out_kernel[(batch * length // _ROWS, heads)](
            y, flat, D.float().contiguous(), out, flat.stride(0), H=heads, P=head_dim, ROWS=_ROWS, num_warps=_WARPS
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return grad, grad, None, None, None


def scan_in(hidden: torch.Tensor, dt: torch.Tensor, D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``hidden [b, t, h, p]`` in fp32, bf16 or fp16, ``dt [b, t, h]`` fp32 and ``D [h]``, ``b * t`` a multiple of 32
    and ``p`` a power of two: the scan's input ``hidden * dt`` in fp32, and the residual ``D * hidden`` as a
    placeholder for :func:`scan_out`, which no one else may read: its value is not written."""
    return _ScanIn.apply(hidden, dt, D)


def scan_out(
    y: torch.Tensor, residual: torch.Tensor, hidden: torch.Tensor, D: torch.Tensor, replay: torch.Tensor | None = None
) -> torch.Tensor:
    """``y [b, t, h, p]`` fp32 plus the ``residual`` of :func:`scan_in` over the same ``hidden`` and ``D``. With
    ``replay``, this output from a checkpoint's first pass, nothing runs and ``y``'s value is not read."""
    return _ScanOut.apply(y, residual, hidden.detach(), D.detach(), replay)
