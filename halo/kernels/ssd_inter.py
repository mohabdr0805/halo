"""Triton kernels for the inter-chunk part of the Mamba-2 chunked scan (SSD), forward and backward: each chunk's
state, the state entering each chunk in one pass over the chunks, and its read-out. With ``chunk_owner``, a row of
documents each starting at a chunk boundary, no state crosses from one document to the next. fp32 products and sums,
the cumulative decay in fp64 as :mod:`halo.kernels.ssd_intra` takes it. Each program owns its outputs: no atomic."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.ssd_edges import dense_rows

# Rows per block, warps, the dot's precision, and the state elements per program of the passing kernels.
_BL, _WARPS, _PREC, _BLK = 32, 4, "ieee", 1024
# Stages of the three kernels that sum a chunk's rows into a state or a group's heads into dB: the best of a sweep on
# H200 at 8k tokens (1, 2, 4, 8 warps x 1 to 4 stages), every output bit for bit the same.
_STAGES = 2
# The read-out and dx kernels, which reload a state per block of rows: rows per block (and the slice of n each dot
# sums), warps, stages; the best of a sweep on H100 at 8k tokens (16 to 128 rows, 1 to 8 warps, 1 to 3 stages).
_OUT_BL, _OUT_WARPS, _OUT_STAGES = 64, 2, 2


@triton.jit
def _state_fwd(
    x_ptr, acum_ptr, b_ptr, s_ptr,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr,
):  # fmt: skip
    # S[p, n] = sum_l exp(a_last - a[l]) x[l, p] B[l, n], per chunk and head
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    g = h // (H // G)
    rp = tl.arange(0, P)
    rn = tl.arange(0, N)
    last = tl.load(acum_ptr + (bc * L + L - 1) * H + h)
    acc = tl.zeros((P, N), dtype=tl.float32)
    for lb in range(0, L, BL):
        rl = lb + tl.arange(0, BL)
        e = tl.exp((last - tl.load(acum_ptr + (bc * L + rl) * H + h)).to(tl.float32))
        xt = tl.load(x_ptr + ((bc * L + rl[None, :]) * H + h) * P + rp[:, None])
        bt = tl.load(b_ptr + ((bc * L + rl[:, None]) * G + g) * N + rn[None, :])
        acc += tl.dot(xt * e[None, :], bt, input_precision=PREC)
    tl.store(s_ptr + (bc * H + h) * (P * N) + rp[:, None] * N + rn[None, :], acc)


# The chunk count takes no specialization, so a step of another length compiles no new variant.
@triton.jit(do_not_specialize=["chunks"])
def _pass_fwd(
    s_ptr, acum_ptr, owner_ptr, hin_ptr, chunks,
    L: tl.constexpr, H: tl.constexpr, PN: tl.constexpr, BLK: tl.constexpr, OWNED: tl.constexpr,
):  # fmt: skip
    # hin[c] = the state entering chunk c, hin[chunks] the final one; a new document starts from zero
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    r = tl.program_id(2) * BLK + tl.arange(0, BLK)
    state = tl.zeros((BLK,), dtype=tl.float32)
    for c in range(0, chunks):
        if OWNED and c > 0:
            same = tl.load(owner_ptr + c) == tl.load(owner_ptr + c - 1)
            state = tl.where(same, state, 0.0)  # not a product: 0 * inf would cross
        tl.store(hin_ptr + ((b * (chunks + 1) + c) * H + h) * PN + r, state)
        decay = tl.exp(tl.load(acum_ptr + ((b * chunks + c) * L + L - 1) * H + h).to(tl.float32))
        state = state * decay + tl.load(s_ptr + ((b * chunks + c) * H + h) * PN + r)
    tl.store(hin_ptr + ((b * (chunks + 1) + chunks) * H + h) * PN + r, state)


@triton.jit(do_not_specialize=["chunks", "s_row"])
def _out_fwd(
    c_ptr, acum_ptr, hin_ptr, ydiag_ptr, hs_ptr, d_ptr, y_ptr, chunks, s_row,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr, SKIP: tl.constexpr,
):  # fmt: skip
    # y[l, p] = y_diag[l, p] + exp(a[l]) sum_n C[l, n] hin[p, n], plus D * hidden[l, p] with SKIP
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    rl = tl.program_id(2) * BL + tl.arange(0, BL)
    g = h // (H // G)
    rp = tl.arange(0, P)
    hin = hin_ptr + (((bc // chunks) * (chunks + 1) + bc % chunks) * H + h) * (P * N)
    e = tl.exp(tl.load(acum_ptr + (bc * L + rl) * H + h).to(tl.float32))
    yt = tl.zeros((P, BL), dtype=tl.float32)  # y transposed: hin's tile in memory order, C's loaded transposed
    for nb in range(0, N, BL):  # the sum over n in slices: a 128-deep fp32 dot spills its operands
        rk = nb + tl.arange(0, BL)
        hk = tl.load(hin + rp[:, None] * N + rk[None, :])
        ck = tl.load(c_ptr + ((bc * L + rl[None, :]) * G + g) * N + rk[:, None])
        yt += tl.dot(hk, ck, input_precision=PREC)
    offs = ((bc * L + rl[None, :]) * H + h) * P + rp[:, None]
    y = tl.load(ydiag_ptr + offs) + yt * e[None, :]
    if SKIP:  # a product of two bf16 is exact in fp32, so a fused multiply-add rounds as the eager sum
        hs = tl.load(hs_ptr + (bc * L + rl[None, :]) * s_row + h * P + rp[:, None]).to(tl.float32)
        y += tl.load(d_ptr + h) * hs
    tl.store(y_ptr + offs, y)


@triton.jit
def _out_bwd_dh(
    dy_ptr, c_ptr, acum_ptr, dh_ptr,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr,
):  # fmt: skip
    # dhin[p, n] = sum_l exp(a[l]) dy[l, p] C[l, n]
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    g = h // (H // G)
    rp = tl.arange(0, P)
    rn = tl.arange(0, N)
    acc = tl.zeros((P, N), dtype=tl.float32)
    for lb in range(0, L, BL):
        rl = lb + tl.arange(0, BL)
        e = tl.exp(tl.load(acum_ptr + (bc * L + rl) * H + h).to(tl.float32))
        dyt = tl.load(dy_ptr + ((bc * L + rl[None, :]) * H + h) * P + rp[:, None])
        ct = tl.load(c_ptr + ((bc * L + rl[:, None]) * G + g) * N + rn[None, :])
        acc += tl.dot(dyt * e[None, :], ct, input_precision=PREC)
    tl.store(dh_ptr + (bc * H + h) * (P * N) + rp[:, None] * N + rn[None, :], acc)


@triton.jit(do_not_specialize=["chunks"])
def _out_bwd_dc(
    dy_ptr, c_ptr, acum_ptr, hin_ptr, dc_ptr, dacum_ptr, chunks,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr,
):  # fmt: skip
    # dC[l, n] = sum over the group's heads of exp(a[l]) dy[l] hin; each head's d/da[l] = <dy[l], y[l]>
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    rl = tl.program_id(2) * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    rn = tl.arange(0, N)
    ct = tl.load(c_ptr + ((bc * L + rl[:, None]) * G + g) * N + rn[None, :])
    hbase = ((bc // chunks) * (chunks + 1) + bc % chunks) * H
    dc = tl.zeros((BL, N), dtype=tl.float32)
    for q in range(0, H // G):
        h = g * (H // G) + q
        e = tl.exp(tl.load(acum_ptr + (bc * L + rl) * H + h).to(tl.float32))
        hin = tl.load(hin_ptr + (hbase + h) * (P * N) + rp[:, None] * N + rn[None, :])  # [P, N]
        dy = tl.load(dy_ptr + ((bc * L + rl[:, None]) * H + h) * P + rp[None, :]) * e[:, None]
        t = tl.dot(dy, hin, input_precision=PREC)
        dc += t
        tl.store(dacum_ptr + (bc * L + rl) * H + h, tl.sum(ct * t, axis=1))  # <dy[l], y[l]> = <C[l], t[l]>
    tl.store(dc_ptr + ((bc * L + rl[:, None]) * G + g) * N + rn[None, :], dc)


@triton.jit(do_not_specialize=["chunks"])
def _pass_bwd(
    dh_ptr, acum_ptr, owner_ptr, hin_ptr, ds_ptr, dlast_ptr, chunks,
    L: tl.constexpr, H: tl.constexpr, PN: tl.constexpr, BLK: tl.constexpr, OWNED: tl.constexpr,
):  # fmt: skip
    # Walking back, grad holds d/dhin[c + 1]: dS[c] = grad, d/da_last[c] = <grad, exp(a_last) hin[c]>, and
    # d/dhin[c] = dhin[c] + exp(a_last) grad; nothing flows across a document boundary.
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    blk = tl.program_id(2)
    r = blk * BLK + tl.arange(0, BLK)
    grad = tl.zeros((BLK,), dtype=tl.float32)
    for i in range(0, chunks):
        c = chunks - 1 - i
        if OWNED and c < chunks - 1:
            same = tl.load(owner_ptr + c + 1) == tl.load(owner_ptr + c)
            grad = tl.where(same, grad, 0.0)
        tl.store(ds_ptr + ((b * chunks + c) * H + h) * PN + r, grad)
        decay = tl.exp(tl.load(acum_ptr + ((b * chunks + c) * L + L - 1) * H + h).to(tl.float32))
        hin = tl.load(hin_ptr + ((b * (chunks + 1) + c) * H + h) * PN + r)
        tl.store(dlast_ptr + (((b * chunks + c) * H + h) * (PN // BLK) + blk), tl.sum(grad * hin) * decay)
        grad = tl.load(dh_ptr + ((b * chunks + c) * H + h) * PN + r) + grad * decay


@triton.jit
def _state_bwd_dx(
    b_ptr, x_ptr, acum_ptr, ds_ptr, dx_ptr, w_ptr,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr,
):  # fmt: skip
    # dx[l, p] = exp(a_last - a[l]) sum_n B[l, n] dS[p, n]; w[l] = <x[l], dx[l]>, the decay's share
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    rl = tl.program_id(2) * BL + tl.arange(0, BL)
    g = h // (H // G)
    rp = tl.arange(0, P)
    last = tl.load(acum_ptr + (bc * L + L - 1) * H + h)
    e = tl.exp((last - tl.load(acum_ptr + (bc * L + rl) * H + h)).to(tl.float32))
    dxt = tl.zeros((P, BL), dtype=tl.float32)  # transposed, as in the read-out
    for nb in range(0, N, BL):
        rk = nb + tl.arange(0, BL)
        dk = tl.load(ds_ptr + (bc * H + h) * (P * N) + rp[:, None] * N + rk[None, :])
        bk = tl.load(b_ptr + ((bc * L + rl[None, :]) * G + g) * N + rk[:, None])
        dxt += tl.dot(dk, bk, input_precision=PREC)
    dxt *= e[None, :]
    xt = tl.load(x_ptr + ((bc * L + rl[None, :]) * H + h) * P + rp[:, None])
    tl.store(dx_ptr + ((bc * L + rl[None, :]) * H + h) * P + rp[:, None], dxt)
    tl.store(w_ptr + (bc * L + rl) * H + h, tl.sum(xt * dxt, axis=0))


@triton.jit
def _state_bwd_db(
    x_ptr, acum_ptr, ds_ptr, db_ptr,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr,
):  # fmt: skip
    # dB[l, n] = sum over the group's heads of exp(a_last - a[l]) x[l] dS
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    rl = tl.program_id(2) * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    rn = tl.arange(0, N)
    db = tl.zeros((BL, N), dtype=tl.float32)
    for q in range(0, H // G):
        h = g * (H // G) + q
        last = tl.load(acum_ptr + (bc * L + L - 1) * H + h)
        e = tl.exp((last - tl.load(acum_ptr + (bc * L + rl) * H + h)).to(tl.float32))
        x = tl.load(x_ptr + ((bc * L + rl[:, None]) * H + h) * P + rp[None, :]) * e[:, None]
        ds = tl.load(ds_ptr + (bc * H + h) * (P * N) + rp[:, None] * N + rn[None, :])
        db += tl.dot(x, ds, input_precision=PREC)
    tl.store(db_ptr + ((bc * L + rl[:, None]) * G + g) * N + rn[None, :], db)


def _dims(x: torch.Tensor, B: torch.Tensor) -> dict:
    *_, length, heads, head_dim = x.shape
    groups, state = B.shape[3:]
    return {"L": length, "H": heads, "G": groups, "P": head_dim, "N": state, "BL": _BL, "PREC": _PREC}


class _SSDInter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, acum, B, C, y_diag, owner, residual, hidden, D):
        batch, chunks, length, heads, head_dim = x.shape
        groups, state = B.shape[3:]
        pn = head_dim * state
        if length % _OUT_BL or state % _OUT_BL or heads % groups or pn % _BLK or (owner is not None and batch != 1):
            raise ValueError(f"x {tuple(x.shape)} a {tuple(a.shape)} B {tuple(B.shape)}")
        x, B, C, y_diag = x.contiguous(), B.contiguous(), C.contiguous(), y_diag.contiguous()
        dims = _dims(x, B)
        s = torch.empty(batch, chunks, heads, head_dim, state, device=x.device, dtype=torch.float32)
        _state_fwd[(batch * chunks, heads)](x, acum, B, s, **dims, num_warps=_WARPS, num_stages=_STAGES)
        hin = torch.empty(batch, chunks + 1, heads, head_dim, state, device=x.device, dtype=torch.float32)
        owned = owner is not None
        _pass_fwd[(batch, heads, pn // _BLK)](
            s, acum, owner if owned else s, hin, chunks, L=length, H=heads, PN=pn, BLK=_BLK, OWNED=owned
        )
        del s
        y = torch.empty_like(x)
        out = dims | {"BL": _OUT_BL}
        skip = hidden is not None
        flat, D = (dense_rows(hidden), D.float().contiguous()) if skip else (y_diag, y_diag)
        _out_fwd[(batch * chunks, heads, length // _OUT_BL)](
            C, acum, hin, y_diag, flat, D, y, chunks, flat.stride(0), **out, SKIP=skip,
            num_warps=_OUT_WARPS, num_stages=_OUT_STAGES,
        )  # fmt: skip
        ctx.residual_shape = None if residual is None else residual.shape
        ctx.save_for_backward(x, acum, B, C, hin, owner)
        final = hin[:, -1].clone()
        ctx.mark_non_differentiable(final)
        return y, final

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _dfinal):
        x, acum, B, C, hin, owner = ctx.saved_tensors
        batch, chunks, length, heads, head_dim = x.shape
        groups, state = B.shape[3:]
        pn = head_dim * state
        dims = _dims(x, B)
        dy = dy.contiguous()
        f32 = {"device": x.device, "dtype": torch.float32}
        dh = torch.empty(batch, chunks, heads, head_dim, state, **f32)
        _out_bwd_dh[(batch * chunks, heads)](dy, C, acum, dh, **dims, num_warps=_WARPS, num_stages=_STAGES)
        dC = torch.empty_like(C)
        dacum = torch.empty(batch, chunks, length, heads, **f32)
        _out_bwd_dc[(batch * chunks, groups, length // _BL)](
            dy, C, acum, hin, dC, dacum, chunks, **dims, num_warps=_WARPS
        )
        ds = torch.empty_like(dh)
        dlast = torch.empty(batch, chunks, heads, pn // _BLK, **f32)
        owned = owner is not None
        _pass_bwd[(batch, heads, pn // _BLK)](
            dh, acum, owner if owned else dh, hin, ds, dlast, chunks, L=length, H=heads, PN=pn, BLK=_BLK, OWNED=owned
        )
        del dh
        dx = torch.empty_like(x)
        w = torch.empty(batch, chunks, length, heads, **f32)
        out = dims | {"BL": _OUT_BL}
        _state_bwd_dx[(batch * chunks, heads, length // _OUT_BL)](
            B, x, acum, ds, dx, w, **out, num_warps=_OUT_WARPS, num_stages=_OUT_STAGES
        )
        dB = torch.empty_like(B)
        _state_bwd_db[(batch * chunks, groups, length // _BL)](
            x, acum, ds, dB, **dims, num_warps=_WARPS, num_stages=_STAGES
        )
        # d/dA_cum[l] is the read-out's r[l] minus the state's w[l]; the chunk's last row also takes the sum of w and the
        # passing's. So d/da[k] = sum_{l >= k} r[l] + sum_{l < k} w[l] + the passing's: the two sums of w that the
        # suffix form subtracts cancel, so the prefix is shifted, never taken as cumsum(w) - w.
        da = dacum.flip(2).cumsum(2).flip(2) + F.pad(w.cumsum(2)[:, :, :-1], (0, 0, 1, 0))
        dresidual = None if ctx.residual_shape is None else dy.view(ctx.residual_shape)
        return dx, da + dlast.sum(-1)[:, :, None], None, dB, dC, dy, None, dresidual, None, None


def ssd_inter(
    x: torch.Tensor,
    a: torch.Tensor,
    acum: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    y_diag: torch.Tensor,
    chunk_owner: torch.Tensor | None = None,
    skip: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x [b, c, l, h, p]`` (dt applied), ``a [b, c, l, h]`` (A * dt), its ``cumulative_decay``, ``B`` and
    ``C [b, c, l, g, n]``, fp32, from a zero state: the inter-chunk output of upstream's chunk scan, added to the
    intra-chunk one ``y_diag [b, c, l, h, p]``, and the final state ``[b, h, p, n]`` (no gradient). ``chunk_owner
    [c]``, for a row of one, names each chunk's document. ``skip``, the ``(residual, hidden, D)`` of
    :func:`halo.kernels.ssd_edges.scan_in` over the same rows: the output is then the scan's, plus ``D * hidden`` read in
    hidden's own dtype, and the residual takes its gradient. Each chunk's state is
    ``S[c] = sum_l exp(A_cum[c, -1] - A_cum[c, l]) x[c, l]^T B[c, l]``, the state entering each chunk
    ``H[c + 1] = exp(A_cum[c, -1]) H[c] + S[c]``, and its read-out ``y[c, l] = exp(A_cum[c, l]) C[c, l] H[c]^T``.
    Upstream joins the chunks with a ``[chunks, chunks]`` decay product per head, quadratic in the chunks, and its
    einsums copy their permuted operands."""
    residual, hidden, D = skip or (None, None, None)
    if skip is not None:
        hidden, D = hidden.detach(), D.detach()
    return _SSDInter.apply(x, a, acum, B, C, y_diag, chunk_owner, residual, hidden, D)
