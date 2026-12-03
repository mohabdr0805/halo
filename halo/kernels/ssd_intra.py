"""Triton kernels for the intra-chunk part of the Mamba-2 chunked scan (SSD), forward and backward:
``y[l] = sum_{s <= l} G[l, s] exp(A_cum[l] - A_cum[s]) x[s]`` per chunk and head, ``G = C B^T`` per group, without
writing the ``[chunk, chunk]`` decay and score tiles of every head to memory. fp32 products and sums, and each
program owns its outputs: no atomic, and a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows of l (or s) per block, and the dot's precision ("ieee": plain fp32, no TF32).
_BL, _PREC = 32, "ieee"
# The forward and dx kernels, best of a sweep on H200 at 8k tokens (1, 2, 4, 8 warps x 1 to 4 stages), every output
# bit for bit the same.
_WARPS, _STAGES = 2, 2
# The fused dG and dA kernel, best of a sweep on H200 (1, 2, 4, 8 warps x 1, 2, 3 stages) at 8k and 49k tokens.
_DGDA_WARPS, _DGDA_STAGES = 1, 1


@triton.jit
def _decay(acum_ptr, a_off, rl, rs, sa_l):
    # exp(A_cum[l] - A_cum[s]) for s <= l, else 0; the difference in fp64.
    al = tl.load(acum_ptr + a_off + rl * sa_l)
    a_s = tl.load(acum_ptr + a_off + rs * sa_l)
    seg = (al[:, None] - a_s[None, :]).to(tl.float32)
    return tl.exp(tl.where(rl[:, None] >= rs[None, :], seg, float("-inf")))


@triton.jit
def _fwd_kernel(
    x_ptr, acum_ptr, g_ptr, y_ptr, hpg,
    sx_bc, sx_l, sx_h, sa_bc, sa_l, sg_bc, sg_g,
    L: tl.constexpr, P: tl.constexpr, BL: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    lb = tl.program_id(2)
    rl = lb * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    x_off = bc * sx_bc + h * sx_h
    a_off = bc * sa_bc + h
    g_off = bc * sg_bc + (h // hpg) * sg_g
    y = tl.zeros((BL, P), dtype=tl.float32)
    for sb in range(0, lb + 1):  # blocks of s past l are all zero
        rs = sb * BL + tl.arange(0, BL)
        m = tl.load(g_ptr + g_off + rl[:, None] * L + rs[None, :]) * _decay(acum_ptr, a_off, rl, rs, sa_l)
        x = tl.load(x_ptr + x_off + rs[:, None] * sx_l + rp[None, :])
        y += tl.dot(m, x, input_precision=PREC)
    tl.store(y_ptr + x_off + rl[:, None] * sx_l + rp[None, :], y)


@triton.jit
def _dx_kernel(
    dy_ptr, acum_ptr, g_ptr, dx_ptr, hpg,
    sx_bc, sx_l, sx_h, sa_bc, sa_l, sg_bc, sg_g,
    L: tl.constexpr, P: tl.constexpr, BL: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    # dx[s] = sum_{l >= s} M[l, s] dy[l]
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    sb = tl.program_id(2)
    rs = sb * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    x_off = bc * sx_bc + h * sx_h
    a_off = bc * sa_bc + h
    g_off = bc * sg_bc + (h // hpg) * sg_g
    dx = tl.zeros((BL, P), dtype=tl.float32)
    for lb in range(sb, L // BL):
        rl = lb * BL + tl.arange(0, BL)
        m = tl.load(g_ptr + g_off + rl[:, None] * L + rs[None, :]) * _decay(acum_ptr, a_off, rl, rs, sa_l)
        dy = tl.load(dy_ptr + x_off + rl[:, None] * sx_l + rp[None, :])
        dx += tl.dot(tl.trans(m), dy, input_precision=PREC)
    tl.store(dx_ptr + x_off + rs[:, None] * sx_l + rp[None, :], dx)


@triton.jit
def _dgda_kernel(
    dy_ptr, x_ptr, acum_ptr, g_ptr, dg_ptr, part_ptr,
    sx_bc, sx_l, sx_h, sa_bc, sa_l, sg_bc, sg_g,
    L: tl.constexpr, P: tl.constexpr, BL: tl.constexpr, HPG: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    # dG and the decay's gradient from one product per head: D = decay * <dy[l], x[s]>, dG = sum over the group's heads
    # of D, Q = D * G. d/da[k] = sum over l >= k > s of Q[l, s]: this program's rows l give part[lb, k], summed by the
    # caller. Walking s in order, each head's carry holds sum_{s' < s} Q; the G tile loads once for the group.
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    lb = tl.program_id(2)
    rl = lb * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    rq = tl.arange(0, HPG)
    g_off = bc * sg_bc + g * sg_g
    carry = tl.zeros((HPG, BL), dtype=tl.float32)  # row q: head q's carry
    for sb in range(0, lb + 1):
        rs = sb * BL + tl.arange(0, BL)
        gt = tl.load(g_ptr + g_off + rl[:, None] * L + rs[None, :])
        acc = tl.zeros((BL, BL), dtype=tl.float32)
        for q in range(0, HPG):
            h = g * HPG + q
            x_off = bc * sx_bc + h * sx_h
            dy = tl.load(dy_ptr + x_off + rl[:, None] * sx_l + rp[None, :])
            xt = tl.load(x_ptr + x_off + rp[:, None] + rs[None, :] * sx_l)
            d = tl.dot(dy, xt, input_precision=PREC) * _decay(acum_ptr, bc * sa_bc + h, rl, rs, sa_l)
            acc += d
            qq = d * gt
            mine = rq[:, None] == q
            c = tl.sum(tl.where(mine, carry, 0.0), axis=0)
            r = c[:, None] + tl.cumsum(qq, axis=1)  # sum over s' <= s of Q[l, s'], what k = s + 1 reads
            part = tl.sum(tl.where(rl[:, None] > rs[None, :], r, 0.0), axis=0)
            tl.store(part_ptr + (bc * (L // BL) + lb) * L * sa_l + (rs + 1) * sa_l + h, part, mask=rs + 1 < L)
            carry += tl.where(mine, tl.sum(qq, axis=1)[None, :], 0.0)
        tl.store(dg_ptr + g_off + rl[:, None] * L + rs[None, :], acc)


def _launch(kernel, grid_mid: int, *tensors, x, acum, G, hpg):
    batch, chunks, length, heads, head_dim = x.shape
    kernel[(batch * chunks, grid_mid, length // _BL)](
        *tensors, hpg,
        x.stride(1), x.stride(2), x.stride(3), acum.stride(1), acum.stride(2), G.stride(1), G.stride(2),
        L=length, P=head_dim, BL=_BL, PREC=_PREC, num_warps=_WARPS, num_stages=_STAGES,
    )  # fmt: skip


class _SSDIntra(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, acum, G, replay: torch.Tensor | None) -> torch.Tensor:
        batch, chunks, length, heads, head_dim = x.shape
        groups = G.shape[2]
        hpg = heads // groups
        if length % _BL or heads % groups or hpg & (hpg - 1) or G.shape != (batch, chunks, groups, length, length):
            raise ValueError(f"x {tuple(x.shape)} a {tuple(a.shape)} G {tuple(G.shape)}")
        x, G = x.contiguous(), G.contiguous()
        if replay is None:
            y = torch.empty_like(x)
            _launch(_fwd_kernel, heads, x, acum, G, y, x=x, acum=acum, G=G, hpg=hpg)
        else:  # the whole output is known, so no one reads this part of it
            y = replay.view_as(x)
        ctx.save_for_backward(x, acum, G)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        x, acum, G = ctx.saved_tensors
        batch, chunks, length, heads = acum.shape
        hpg = heads // G.shape[2]
        dy = dy.contiguous()
        dx, dG = torch.empty_like(x), torch.zeros_like(G)
        part = torch.zeros(batch * chunks, length // _BL, length, heads, device=x.device, dtype=torch.float32)
        _launch(_dx_kernel, heads, dy, acum, G, dx, x=x, acum=acum, G=G, hpg=hpg)
        _dgda_kernel[(batch * chunks, G.shape[2], length // _BL)](
            dy, x, acum, G, dG, part,
            x.stride(1), x.stride(2), x.stride(3), acum.stride(1), acum.stride(2), G.stride(1), G.stride(2),
            L=length, P=x.shape[-1], BL=_BL, HPG=hpg, PREC=_PREC, num_warps=_DGDA_WARPS, num_stages=_DGDA_STAGES,
        )  # fmt: skip
        return dx, part.sum(1).view(acum.shape), None, dG, None


def cumulative_decay(a: torch.Tensor) -> torch.Tensor:
    """The fp64 running sum of ``a [b, c, l, h]`` along each chunk, which the scan's kernels take beside ``a``; its
    gradient goes through ``a``."""
    return torch.cumsum(a.detach().double(), dim=2)


def ssd_intra(
    x: torch.Tensor,
    a: torch.Tensor,
    acum: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    replay: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x [b, c, l, h, p]`` (dt applied), ``a [b, c, l, h]`` (A * dt), its :func:`cumulative_decay`, ``B`` and
    ``C [b, c, l, g, n]``, fp32: the intra-chunk output ``[b, c, l, h, p]`` of upstream's
    ``einsum(C B^T * exp(segment_sum(A)), x)``. ``G`` stays a cuBLAS product, so its gradient reaches ``B`` and ``C``
    through autograd. The cumulative decay is in fp64, so a segment ``A_cum[l] - A_cum[s]`` is exact to fp32 however
    long the prefix. With ``replay``, the scan's output from a checkpoint's first pass, only the gradients are left to
    compute and the value returned is not the intra-chunk output."""
    G = torch.matmul(C.permute(0, 1, 3, 2, 4), B.permute(0, 1, 3, 4, 2))  # [b, c, g, l, s]
    return _SSDIntra.apply(x, a, acum, G, replay)
