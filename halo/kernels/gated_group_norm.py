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

# Rows one program walks through; the weight gradient keeps one fp32 partial per block of rows.
_ROWS = 32


@triton.jit
def _gated(x_ptr, gate_ptr, offs, mask):
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    return x, g, x * (g * tl.sigmoid(g))


@triton.jit
def _fwd_kernel(
    x_ptr, gate_ptr, w_ptr, out_ptr, rstd_ptr, rows, features, group, eps,
    ROWS: tl.constexpr, BLOCK: tl.constexpr, ROUND_X: tl.constexpr,
):  # fmt: skip
    row0 = tl.program_id(0) * ROWS
    gi = tl.program_id(1)
    cols = gi * group + tl.arange(0, BLOCK)
    in_group = tl.arange(0, BLOCK) < group
    w = tl.load(w_ptr + cols, mask=in_group, other=0.0).to(tl.float32)
    groups = features // group
    for r in tl.range(0, ROWS):
        row = row0 + r
        if row < rows:
            offs = row.to(tl.int64) * features + cols
            _, _, z = _gated(x_ptr, gate_ptr, offs, in_group)
            rstd = tl.rsqrt(tl.sum(z * z, axis=0) / group + eps)
            tl.store(rstd_ptr + row * groups + gi, rstd)
            n = z * rstd
            if ROUND_X:  # the eager form casts back to the input's dtype before the weight
                n = n.to(x_ptr.dtype.element_ty).to(tl.float32)
            tl.store(out_ptr + offs, (w * n).to(out_ptr.dtype.element_ty), mask=in_group)


@triton.jit
def _bwd_kernel(
    dy_ptr, x_ptr, gate_ptr, w_ptr, rstd_ptr, dx_ptr, dgate_ptr, dw_ptr, rows, features, group,
    ROWS: tl.constexpr, BLOCK: tl.constexpr, ROUND_X: tl.constexpr,
):  # fmt: skip
    # With z = x * silu(g), n = z * r, r = rsqrt(mean(z^2) + eps), y = w * n: dz = r * (dn - n * mean(dn * n)), dn = w * dy.
    row0 = tl.program_id(0) * ROWS
    gi = tl.program_id(1)
    cols = gi * group + tl.arange(0, BLOCK)
    in_group = tl.arange(0, BLOCK) < group
    w = tl.load(w_ptr + cols, mask=in_group, other=0.0).to(tl.float32)
    groups = features // group
    dw = tl.zeros((BLOCK,), dtype=tl.float32)
    for r in tl.range(0, ROWS):
        row = row0 + r
        if row < rows:
            offs = row.to(tl.int64) * features + cols
            x, g, z = _gated(x_ptr, gate_ptr, offs, in_group)
            rstd = tl.load(rstd_ptr + row * groups + gi)
            dy = tl.load(dy_ptr + offs, mask=in_group, other=0.0).to(tl.float32)
            n = z * rstd
            n_out = n
            if ROUND_X:
                n_out = n.to(x_ptr.dtype.element_ty).to(tl.float32)
            dw += dy * n_out
            dn = dy * w
            dz = rstd * (dn - n * (tl.sum(dn * n, axis=0) / group))
            s = tl.sigmoid(g)
            tl.store(dx_ptr + offs, (dz * g * s).to(dx_ptr.dtype.element_ty), mask=in_group)
            dg = dz * x * s * (1.0 + g * (1.0 - s))
            tl.store(dgate_ptr + offs, dg.to(dgate_ptr.dtype.element_ty), mask=in_group)
    tl.store(dw_ptr + tl.program_id(0).to(tl.int64) * features + cols, dw, mask=in_group)


def _launch_shape(rows: int, features: int, group: int):
    return (triton.cdiv(rows, _ROWS), features // group), triton.next_power_of_2(group)


class _GatedGroupRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float):
        shape, features = x.shape, x.shape[-1]
        if features % group or gate.shape != shape or weight.shape != (features,):
            raise ValueError(f"x {tuple(shape)}, gate {tuple(gate.shape)}, weight {tuple(weight.shape)}, group {group}")
        x, gate, weight = x.reshape(-1, features).contiguous(), gate.reshape(-1, features).contiguous(), weight.contiguous()
        rows = x.shape[0]
        grid, block = _launch_shape(rows, features, group)
        out = torch.empty_like(x, dtype=torch.promote_types(weight.dtype, x.dtype))
        rstd = torch.empty(rows, features // group, device=x.device, dtype=torch.float32)
        round_x = x.dtype != torch.float32
        _fwd_kernel[grid](x, gate, weight, out, rstd, rows, features, group, eps, ROWS=_ROWS, BLOCK=block, ROUND_X=round_x)
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.group, ctx.round_x = group, round_x
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        x, gate, weight, rstd = ctx.saved_tensors
        rows, features = x.shape
        grid, block = _launch_shape(rows, features, ctx.group)
        dx, dgate = torch.empty_like(x), torch.empty_like(gate)
        dw = torch.empty(grid[0], features, device=x.device, dtype=torch.float32)
        _bwd_kernel[grid](
            dy.reshape(rows, features).contiguous(), x, gate, weight, rstd, dx, dgate, dw, rows, features, ctx.group,
            ROWS=_ROWS, BLOCK=block, ROUND_X=ctx.round_x,
        )  # fmt: skip
        shape = dy.shape
        return dx.view(shape), dgate.view(shape), dw.sum(0).to(weight.dtype), None, None


def gated_group_rms_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float):
    """``weight * rms_norm(x * silu(gate))``, the mean of squares taken per ``group`` consecutive features, in fp32; the
    output takes the dtype ``weight * x`` would. Same roundings as ``NemotronHRMSNormGated``."""
    return _GatedGroupRMSNorm.apply(x, gate, weight, group, eps)
