"""Triton kernels for the gated group RMS norm of a Mamba-2 mixer: ``rms_norm(x * silu(gate))`` per group of features,
scaled by a weight, forward and backward in one pass each over memory. The eager form runs eight fp32 elementwise ops
and a reduction, each a round trip of ``[tokens, features]`` fp32 through memory, and runs again under recompute.
Each program takes a block of rows of one group, so the weight's gradient sums per program with no atomic and a run is
repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows per program, R at a time, and warps: the best of a sweep on H100 at 2k, 8k and 32k tokens, within 2% of each
# size's own best. The weight gradient keeps one fp32 partial per program.
_ROWS, _R, _WARPS = 32, 1, 4


@triton.jit
def _tile(row0, gi, rows, features, gate_stride, group, R: tl.constexpr, BLOCK: tl.constexpr):
    r = row0 + tl.arange(0, R)
    c = tl.arange(0, BLOCK)
    mask = (r < rows)[:, None] & (c < group)[None, :]
    r64, col = r.to(tl.int64)[:, None], (gi * group + c)[None, :]
    return r, r64 * features + col, r64 * gate_stride + col, mask


# The row count and the gate's stride take no specialization, so a step of another length compiles no new variant.
@triton.jit(do_not_specialize=["rows", "gate_stride"])
def _fwd_kernel(
    x_ptr, gate_ptr, w_ptr, out_ptr, rstd_ptr, rows, features, gate_stride, group, eps,
    ROWS: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr, ROUND_X: tl.constexpr,
):  # fmt: skip
    gi = tl.program_id(1)
    c = tl.arange(0, BLOCK)
    w = tl.load(w_ptr + gi * group + c, mask=c < group, other=0.0).to(tl.float32)[None, :]
    groups = features // group
    for start in tl.range(0, ROWS, R):
        r, offs, gate_offs, mask = _tile(
            tl.program_id(0) * ROWS + start, gi, rows, features, gate_stride, group, R, BLOCK
        )
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + gate_offs, mask=mask, other=0.0).to(tl.float32)
        z = x * (g * tl.sigmoid(g))
        rstd = tl.rsqrt(tl.sum(z * z, axis=1) / group + eps)
        tl.store(rstd_ptr + r * groups + gi, rstd, mask=r < rows)
        n = z * rstd[:, None]
        if ROUND_X:  # the eager form casts back to the input's dtype before the weight
            n = n.to(x_ptr.dtype.element_ty).to(tl.float32)
        tl.store(out_ptr + offs, (w * n).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["rows", "gate_stride"])
def _bwd_kernel(
    dy_ptr, x_ptr, gate_ptr, w_ptr, rstd_ptr, dx_ptr, dgate_ptr, dw_ptr, rows, features, gate_stride, group,
    ROWS: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr, ROUND_X: tl.constexpr,
):  # fmt: skip
    # z = x * silu(g), n = z * r, r = rsqrt(mean(z^2) + eps), y = w * n: dz = r * (dn - n * mean(dn * n)), dn = w * dy.
    gi = tl.program_id(1)
    c = tl.arange(0, BLOCK)
    w = tl.load(w_ptr + gi * group + c, mask=c < group, other=0.0).to(tl.float32)[None, :]
    groups = features // group
    dw = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in tl.range(0, ROWS, R):
        r, offs, gate_offs, mask = _tile(
            tl.program_id(0) * ROWS + start, gi, rows, features, gate_stride, group, R, BLOCK
        )
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + gate_offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + r * groups + gi, mask=r < rows, other=0.0)[:, None]
        s = tl.sigmoid(g)
        n = x * (g * s) * rstd
        n_out = n
        if ROUND_X:
            n_out = n.to(x_ptr.dtype.element_ty).to(tl.float32)
        dw += tl.sum(dy * n_out, axis=0)
        dn = dy * w
        dz = rstd * (dn - n * (tl.sum(dn * n, axis=1) / group)[:, None])
        tl.store(dx_ptr + offs, (dz * g * s).to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dgate_ptr + offs, (dz * x * s * (1.0 + g * (1.0 - s))).to(dgate_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_ptr + tl.program_id(0).to(tl.int64) * features + gi * group + c, dw, mask=c < group)


def _launch_shape(rows: int, features: int, group: int):
    return (triton.cdiv(rows, _ROWS), features // group), triton.next_power_of_2(group)


class _GatedGroupRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float, out_dtype):
        shape, features = x.shape, x.shape[-1]
        if features % group or gate.shape != shape or weight.shape != (features,):
            raise ValueError(f"x {tuple(shape)} gate {tuple(gate.shape)} weight {tuple(weight.shape)} group {group}")
        # The gate is a slice of the mixer's input projection: rows of it are read in place, through their stride.
        x, gate = x.reshape(-1, features).contiguous(), gate.reshape(-1, features)
        gate = gate if gate.stride(1) == 1 else gate.contiguous()
        weight = weight.contiguous()
        rows = x.shape[0]
        grid, block = _launch_shape(rows, features, group)
        out = torch.empty_like(x, dtype=out_dtype or torch.promote_types(weight.dtype, x.dtype))
        rstd = torch.empty(rows, features // group, device=x.device, dtype=torch.float32)
        round_x = x.dtype != torch.float32
        _fwd_kernel[grid](
            x, gate, weight, out, rstd, rows, features, gate.stride(0), group, eps,
            ROWS=_ROWS, R=_R, BLOCK=block, ROUND_X=round_x, num_warps=_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.group, ctx.round_x = group, round_x
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        x, gate, weight, rstd = ctx.saved_tensors
        rows, features = x.shape
        grid, block = _launch_shape(rows, features, ctx.group)
        dx, dgate = torch.empty_like(x), torch.empty_like(gate, memory_format=torch.contiguous_format)
        dw = torch.empty(grid[0], features, device=x.device, dtype=torch.float32)
        _bwd_kernel[grid](
            dy.reshape(rows, features).contiguous(), x, gate, weight, rstd, dx, dgate, dw, rows, features,
            gate.stride(0), ctx.group,
            ROWS=_ROWS, R=_R, BLOCK=block, ROUND_X=ctx.round_x, num_warps=_WARPS,
        )  # fmt: skip
        shape = dy.shape
        return dx.view(shape), dgate.view(shape), dw.sum(0).to(weight.dtype), None, None, None


def gated_group_rms_norm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
):
    """``weight * rms_norm(x * silu(gate))``, the mean of squares taken per ``group`` consecutive features, in fp32;
    the output takes the dtype ``weight * x`` would. Same roundings as ``NemotronHRMSNormGated``. ``out_dtype``, for an
    fp32 ``x`` whose caller casts the output right after: the kernel stores it there, the cast's one rounding."""
    if out_dtype is not None and x.dtype != torch.float32:
        raise ValueError(f"out_dtype {out_dtype} for an input in {x.dtype} would round twice")
    return _GatedGroupRMSNorm.apply(x, gate, weight, group, eps, out_dtype)
