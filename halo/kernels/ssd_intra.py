"""Triton kernels for the intra-chunk part of the Mamba-2 chunked scan (SSD), forward and backward:
``y[l] = sum_{s <= l} G[l, s] exp(A_cum[l] - A_cum[s]) x[s]`` per chunk and head, ``G = C B^T`` per group, without
writing the ``[chunk, chunk]`` decay and score tiles of every head to memory. fp32 products and sums, and each
program owns its outputs: no atomic, and a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

# Rows of l (or s) per block, and the dot's precision ("ieee": plain fp32, no TF32).
_BL, _PREC = 32, "ieee"
# The apply kernel, forward and dx, best of a sweep on H200 at 8k tokens (1, 2, 4, 8 warps x 1 to 4 stages), every
# output bit for bit the same.
_WARPS, _STAGES = 2, 2
# The fused dG and dA kernel, best of a sweep on H200 (1, 2 warps x 1, 2 stages) at 1k, 8k and 49k tokens.
_DGDA_WARPS, _DGDA_STAGES = 1, 2


@triton.jit
def _decay(acum_ptr, a_off, rl, rs, H):
    # exp(A_cum[l] - A_cum[s]) for s <= l, else 0; the difference in fp64.
    al = tl.load(acum_ptr + a_off + rl * H)
    a_s = tl.load(acum_ptr + a_off + rs * H)
    seg = (al[:, None] - a_s[None, :]).to(tl.float32)
    return tl.exp(tl.where(rl[:, None] >= rs[None, :], seg, float("-inf")))


@triton.jit(do_not_specialize=["s_row"])
def _apply_kernel(
    v_ptr, acum_ptr, g_ptr, out_ptr,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, BL: tl.constexpr, PREC: tl.constexpr,
    TRANSPOSE: tl.constexpr, product=None, other=None, scale=None, w_ptr=None, s_row=0,
    JOINT: tl.constexpr = False, SKIP: tl.constexpr = False,
):  # fmt: skip
    # out[l] = sum_{s <= l} M[l, s] v[s], y from x; TRANSPOSE: out[s] = sum_{l >= s} M[l, s] v[l], dx from dy.
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    ob = tl.program_id(2)
    ro = ob * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    x_off = bc * L * H * P + h * P
    a_off = bc * L * H + h
    g_off = (bc * G + h // (H // G)) * L * L
    acc = tl.zeros((BL, P), dtype=tl.float32)
    first, last = 0, ob + 1  # blocks of s past l are all zero
    if TRANSPOSE:
        first, last = ob, L // BL
    for vb in range(first, last):
        rv = vb * BL + tl.arange(0, BL)
        rl, rs = ro, rv
        if TRANSPOSE:
            rl, rs = rv, ro
        m = tl.load(g_ptr + g_off + rl[:, None] * L + rs[None, :]) * _decay(acum_ptr, a_off, rl, rs, H)
        if TRANSPOSE:
            m = tl.trans(m)
        v = tl.load(v_ptr + x_off + rv[:, None] * (H * P) + rp[None, :])
        acc += tl.dot(m, v, input_precision=PREC)
    offs = x_off + ro[:, None] * (H * P) + rp[None, :]
    if JOINT:
        # cuBLAS multiplied all heads of a group together; each thread reads its row of the result transposed.
        t = tl.load(product + ((bc * H + h) * P + rp[None, :]) * L + ro[:, None])
        a = tl.load(acum_ptr + a_off + ro * H)
        if TRANSPOSE:
            a = tl.load(acum_ptr + a_off + (L - 1) * H) - a
        # Round the read-out before adding the diagonal, as the inter-chunk kernel does.
        t = libdevice.mul_rn(t, tl.exp(a.to(tl.float32))[:, None])
        if TRANSPOSE:
            x = tl.load(other + offs)
            tl.store(w_ptr + a_off + ro * H, tl.sum(x * t, axis=1))
        acc += t
        if SKIP:
            hs = tl.load(other + (bc * L + ro[:, None]) * s_row + h * P + rp[None, :]).to(tl.float32)
            acc = tl.fma(tl.load(scale + h), hs, acc)
    tl.store(out_ptr + offs, acc)


@triton.jit
def _dgda_kernel(
    dy_ptr, x_ptr, acum_ptr, g_ptr, dg_ptr, part_ptr,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, BL: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    # dG and the decay's gradient from one product per head: D = decay * <dy[l], x[s]>, dG = sum over the group's heads
    # of D, Q = D * G, d/da[k] = sum over l >= k > s of Q[l, s]. One program per tile (lb, sb), sb <= lb, so no carry
    # between tiles: each writes its share of every k to its own slot of part, summed by the caller. On the diagonal,
    # a row scan of Q read at k = s + 1. Below it, every row is past the block sb and every column before the block lb:
    # the running column sums go to k in block sb, the tile's total to the blocks between, and the running row sums
    # taken from the end to k in block lb. Only additions, no difference of sums.
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    t = tl.program_id(2)
    lb = t * 0
    for i in tl.static_range(1, L // BL):
        lb += (t >= i * (i + 1) // 2).to(tl.int32)
    sb = t - lb * (lb + 1) // 2
    rb = tl.arange(0, BL)
    rl = lb * BL + rb
    rs = sb * BL + rb
    rp = tl.arange(0, P)
    HPG: tl.constexpr = H // G
    g_off = (bc * G + g) * L * L
    p_off = (bc * ((L // BL) * (L // BL + 1) // 2) + t) * L * H
    gt = tl.load(g_ptr + g_off + rl[:, None] * L + rs[None, :])
    acc = tl.zeros((BL, BL), dtype=tl.float32)
    for q in range(0, HPG):
        h = g * HPG + q
        x_off = bc * L * H * P + h * P
        dy = tl.load(dy_ptr + x_off + rl[:, None] * (H * P) + rp[None, :])
        xt = tl.load(x_ptr + x_off + rp[:, None] + rs[None, :] * (H * P))
        d = tl.dot(dy, xt, input_precision=PREC) * _decay(acum_ptr, bc * L * H + h, rl, rs, H)
        acc += d
        qq = d * gt
        if lb == sb:
            r = tl.cumsum(qq, axis=1)  # sum over s' <= s of Q[l, s'], what k = s + 1 reads
            part = tl.sum(tl.where(rl[:, None] > rs[None, :], r, 0.0), axis=0)
            tl.store(part_ptr + p_off + (rs + 1) * H + h, part, mask=rb + 1 < BL)
        else:
            tl.store(part_ptr + p_off + (rs + 1) * H + h, tl.cumsum(tl.sum(qq, axis=0), axis=0), mask=rb + 1 < BL)
            row = tl.sum(qq, axis=1)
            tl.store(part_ptr + p_off + rl * H + h, tl.cumsum(row, axis=0, reverse=True))
            total = tl.zeros((BL,), dtype=tl.float32) + tl.sum(row, axis=0)
            for kb in range(sb + 1, lb):
                tl.store(part_ptr + p_off + (kb * BL + rb) * H + h, total)
    tl.store(dg_ptr + g_off + rl[:, None] * L + rs[None, :], acc)


def _apply(v: torch.Tensor, acum: torch.Tensor, G: torch.Tensor, transpose: bool) -> torch.Tensor:
    batch, chunks, length, heads, head_dim = v.shape
    out = torch.empty_like(v)
    _apply_kernel[(batch * chunks, heads, length // _BL)](
        v, acum, G, out, L=length, H=heads, G=G.shape[2], P=head_dim, BL=_BL, PREC=_PREC, TRANSPOSE=transpose,
        num_warps=_WARPS, num_stages=_STAGES,
    )  # fmt: skip
    return out


class _SSDIntra(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, a: torch.Tensor, acum: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        batch, chunks, length, heads, head_dim = x.shape
        groups = G.shape[2]
        hpg = heads // groups
        if length % _BL or heads % groups or hpg & (hpg - 1) or G.shape != (batch, chunks, groups, length, length):
            raise ValueError(f"x {tuple(x.shape)} a {tuple(a.shape)} G {tuple(G.shape)}")
        x, acum, G = x.contiguous(), acum.contiguous(), G.contiguous()  # the kernels index by shape
        ctx.save_for_backward(x, acum, G)
        return _apply(x, acum, G, transpose=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        x, acum, G = ctx.saved_tensors
        dy = dy.contiguous()
        dx = _apply(dy, acum, G, transpose=True)
        dG, da = gram_grads(dy, x, acum, G)
        return dx, da, None, dG


def gram_grads(dy, x, acum, G):
    batch, chunks, length, heads = acum.shape
    blocks = length // _BL
    dG = torch.zeros_like(G)
    part = torch.zeros(batch * chunks, blocks * (blocks + 1) // 2, length, heads, device=x.device, dtype=torch.float32)
    _dgda_kernel[(batch * chunks, G.shape[2], blocks * (blocks + 1) // 2)](
        dy, x, acum, G, dG, part,
        L=length, H=heads, G=G.shape[2], P=x.shape[-1], BL=_BL, PREC=_PREC,
        num_warps=_DGDA_WARPS, num_stages=_DGDA_STAGES,
    )  # fmt: skip
    return dG, part.sum(1).view(acum.shape)


def joint_apply(v, acum, G, product, other, D, w=None):
    """The diagonal contraction plus the inter-chunk projection in ``product``. With ``w`` write dx and the
    inter-chunk dx's dot with x; otherwise the read-out, adding the residual from ``other`` when ``D`` is set."""
    batch, chunks, length, heads, head_dim = v.shape
    out = torch.empty_like(v)
    _apply_kernel[(batch * chunks, heads, length // _BL)](
        v, acum, G, out, L=length, H=heads, G=G.shape[2], P=head_dim, BL=_BL, PREC=_PREC, TRANSPOSE=w is not None,
        product=product, other=other, scale=D, w_ptr=w, s_row=other.stride(0) if D is not None else 0,
        JOINT=True, SKIP=D is not None, num_warps=_WARPS, num_stages=_STAGES,
    )  # fmt: skip
    return out


def cumulative_decay(a: torch.Tensor) -> torch.Tensor:
    """The fp64 running sum of ``a [b, c, l, h]`` along each chunk, which the scan's kernels take beside ``a``; its
    gradient goes through ``a``."""
    return torch.cumsum(a.detach().double(), dim=2)


def ssd_intra(x: torch.Tensor, a: torch.Tensor, acum: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """``x [b, c, l, h, p]`` (dt applied), ``a [b, c, l, h]`` (A * dt), its :func:`cumulative_decay`, ``B`` and
    ``C [b, c, l, g, n]``, fp32: the intra-chunk output ``[b, c, l, h, p]`` of upstream's
    ``einsum(C B^T * exp(segment_sum(A)), x)``. ``G`` stays a cuBLAS product, so its gradient reaches ``B`` and ``C``
    through autograd. The cumulative decay is in fp64, so a segment ``A_cum[l] - A_cum[s]`` keeps the digits an fp32
    prefix loses as it grows."""
    G = torch.matmul(C.permute(0, 1, 3, 2, 4), B.permute(0, 1, 3, 4, 2))  # [b, c, g, l, s]
    return _SSDIntra.apply(x, a, acum, G)
