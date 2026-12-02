"""Triton kernels for the intra-chunk part of the Mamba-2 chunked scan (SSD), forward and backward:
``y[l] = sum_{s <= l} G[l, s] exp(A_cum[l] - A_cum[s]) x[s]`` per chunk and head, ``G = C B^T`` per group, without
writing the ``[chunk, chunk]`` decay and score tiles of every head to memory. ``G`` stays a cuBLAS product, so its
gradient reaches ``B`` and ``C`` through autograd. fp32 products and sums; the cumulative decay is taken in fp64, so a
segment ``A_cum[l] - A_cum[s]`` is exact to fp32 however long the prefix. Each program owns its outputs: no atomic,
and a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows of l (or s) per block, warps, and the dot's precision ("ieee": plain fp32, no TF32).
_BL, _WARPS, _PREC = 32, 4, "ieee"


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
    dy_ptr, x_ptr, acum_ptr, g_ptr, dx_ptr, xdx_ptr, hpg,
    sx_bc, sx_l, sx_h, sa_bc, sa_l, sg_bc, sg_g,
    L: tl.constexpr, P: tl.constexpr, BL: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    # dx[s] = sum_{l >= s} M[l, s] dy[l]; and <x[s], dx[s]> for the decay's gradient.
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
    x = tl.load(x_ptr + x_off + rs[:, None] * sx_l + rp[None, :])
    tl.store(xdx_ptr + a_off + rs * sa_l, tl.sum(x * dx, axis=1))


@triton.jit
def _dg_kernel(
    dy_ptr, x_ptr, y_ptr, acum_ptr, dg_ptr, dyy_ptr, hpg,
    sx_bc, sx_l, sx_h, sa_bc, sa_l, sg_bc, sg_g,
    L: tl.constexpr, P: tl.constexpr, BL: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    # dG[l, s] = sum over the group's heads of decay[l, s] <dy[l], x[s]>; and <dy[l], y[l]> per head.
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    lb = tl.program_id(2)
    rl = lb * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    for q in range(0, hpg):
        h = g * hpg + q
        off = bc * sx_bc + h * sx_h + rl[:, None] * sx_l + rp[None, :]
        dyy = tl.sum(tl.load(dy_ptr + off) * tl.load(y_ptr + off), axis=1)
        tl.store(dyy_ptr + bc * sa_bc + h + rl * sa_l, dyy)
    g_off = bc * sg_bc + g * sg_g
    for sb in range(0, lb + 1):
        rs = sb * BL + tl.arange(0, BL)
        acc = tl.zeros((BL, BL), dtype=tl.float32)
        for q in range(0, hpg):
            h = g * hpg + q
            x_off = bc * sx_bc + h * sx_h
            dy = tl.load(dy_ptr + x_off + rl[:, None] * sx_l + rp[None, :])
            x = tl.load(x_ptr + x_off + rs[:, None] * sx_l + rp[None, :])
            dots = tl.dot(dy, tl.trans(x), input_precision=PREC)
            acc += dots * _decay(acum_ptr, bc * sa_bc + h, rl, rs, sa_l)
        tl.store(dg_ptr + g_off + rl[:, None] * L + rs[None, :], acc)


def _launch(kernel, grid_mid: int, *tensors, x, acum, G, hpg):
    batch, chunks, length, heads, head_dim = x.shape
    kernel[(batch * chunks, grid_mid, length // _BL)](
        *tensors, hpg,
        x.stride(1), x.stride(2), x.stride(3), acum.stride(1), acum.stride(2), G.stride(1), G.stride(2),
        L=length, P=head_dim, BL=_BL, PREC=_PREC, num_warps=_WARPS,
    )  # fmt: skip


class _SSDIntra(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, a: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        batch, chunks, length, heads, head_dim = x.shape
        groups = G.shape[2]
        if length % _BL or heads % groups or G.shape != (batch, chunks, groups, length, length):
            raise ValueError(f"x {tuple(x.shape)} a {tuple(a.shape)} G {tuple(G.shape)}")
        x, G = x.contiguous(), G.contiguous()
        acum = torch.cumsum(a.double(), dim=2).contiguous()
        y = torch.empty_like(x)
        _launch(_fwd_kernel, heads, x, acum, G, y, x=x, acum=acum, G=G, hpg=heads // groups)
        ctx.save_for_backward(x, acum, G, y)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        x, acum, G, y = ctx.saved_tensors
        heads, groups = x.shape[3], G.shape[2]
        dy = dy.contiguous()
        dx, dG = torch.empty_like(x), torch.zeros_like(G)
        xdx, dyy = torch.empty_like(acum, dtype=torch.float32), torch.empty_like(acum, dtype=torch.float32)
        hpg = heads // groups
        _launch(_dx_kernel, heads, dy, x, acum, G, dx, xdx, x=x, acum=acum, G=G, hpg=hpg)
        _launch(_dg_kernel, groups, dy, x, y, acum, dG, dyy, x=x, acum=acum, G=G, hpg=hpg)
        # d/dA_cum[l] = <dy[l], y[l]> - <x[l], dx[l]>, then back through the cumulative sum: a suffix sum per chunk.
        d_acum = dyy.double() - xdx.double()
        da = d_acum.flip(2).cumsum(2).flip(2)
        return dx, da.to(torch.float32), dG


def ssd_intra(x: torch.Tensor, a: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """``x [b, c, l, h, p]`` (dt applied), ``a [b, c, l, h]`` (A * dt), ``B`` and ``C [b, c, l, g, n]``, fp32: the
    intra-chunk output ``[b, c, l, h, p]`` of upstream's ``einsum(C B^T * exp(segment_sum(A)), x)``."""
    G = torch.matmul(C.permute(0, 1, 3, 2, 4), B.permute(0, 1, 3, 4, 2))  # [b, c, g, l, s]
    return _SSDIntra.apply(x, a, G)
