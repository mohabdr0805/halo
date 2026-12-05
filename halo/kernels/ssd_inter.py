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
from halo.kernels.ssd_intra import _apply, gram_grads, joint_apply

# Rows per block, warps, the dot's precision, and the state elements per program of the passing kernels.
_BL, _WARPS, _PREC, _BLK = 32, 4, "ieee", 1024
# Stages of the kernels that sum a chunk's rows into a state (or its gradient) or a group's heads into dB: the best of
# a sweep on H200 at 8k tokens (1, 2, 4, 8 warps x 1 to 4 stages), every output bit for bit the same.
_STAGES = 2
# The read-out and dx kernels, which reload a state per block of rows: rows per block (and the slice of n each dot
# sums), warps, stages; the best of a sweep on H100 at 8k tokens (16 to 128 rows, 1 to 8 warps, 1 to 3 stages).
_OUT_BL, _OUT_WARPS, _OUT_STAGES = 64, 2, 2


@triton.jit
def _head_sum(
    v_ptr, acum_ptr, k_ptr, out_ptr,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr, FROM_LAST: tl.constexpr, PACKED: tl.constexpr = False,
):  # fmt: skip
    # out[p, n] = sum_l w[l] v[l, p] K[l, n], per chunk and head: the chunk's state S from x and B with
    # w = exp(a_last - a[l]) (FROM_LAST), or the read-out's d/dhin from dy and C with w = exp(a[l])
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    g = h // (H // G)
    rp = tl.arange(0, P)
    rn = tl.arange(0, N)
    if FROM_LAST:
        last = tl.load(acum_ptr + (bc * L + L - 1) * H + h)
    acc = tl.zeros((P, N), dtype=tl.float32)
    for lb in range(0, L, BL):
        rl = lb + tl.arange(0, BL)
        a = tl.load(acum_ptr + (bc * L + rl) * H + h)
        if FROM_LAST:
            a = last - a
        e = tl.exp(a.to(tl.float32))
        vt = tl.load(v_ptr + ((bc * L + rl[None, :]) * H + h) * P + rp[:, None])
        krow = (bc * G + g) * L + rl if PACKED else (bc * L + rl) * G + g
        kt = tl.load(k_ptr + krow[:, None] * N + rn[None, :])
        acc += tl.dot(vt * e[None, :], kt, input_precision=PREC)
    tl.store(out_ptr + (bc * H + h) * (P * N) + rp[:, None] * N + rn[None, :], acc)


# The chunk count takes no specialization, so a step of another length compiles no new variant.
@triton.jit(do_not_specialize=["chunks"])
def _pass_fwd(
    s_ptr, acum_ptr, owner_ptr, hin_ptr, final_ptr, chunks,
    L: tl.constexpr, H: tl.constexpr, PN: tl.constexpr, BLK: tl.constexpr, OWNED: tl.constexpr,
):  # fmt: skip
    # hin[c] = the state entering chunk c. Write the final state separately so hin stays dense over (b, c).
    # A new document starts from zero.
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    r = tl.program_id(2) * BLK + tl.arange(0, BLK)
    state = tl.zeros((BLK,), dtype=tl.float32)
    for c in range(0, chunks):
        if OWNED and c > 0:
            same = tl.load(owner_ptr + c) == tl.load(owner_ptr + c - 1)
            state = tl.where(same, state, 0.0)  # not a product: 0 * inf would cross
        tl.store(hin_ptr + ((b * chunks + c) * H + h) * PN + r, state)
        decay = tl.exp(tl.load(acum_ptr + ((b * chunks + c) * L + L - 1) * H + h).to(tl.float32))
        state = state * decay + tl.load(s_ptr + ((b * chunks + c) * H + h) * PN + r)
    tl.store(final_ptr + (b * H + h) * PN + r, state)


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
    hin = hin_ptr + (bc * H + h) * (P * N)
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


@triton.jit(do_not_specialize=["chunks"])
def _group_sum(
    v_ptr, acum_ptr, s_ptr, out_ptr, c_ptr, dacum_ptr, chunks,
    L: tl.constexpr, H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BL: tl.constexpr,
    PREC: tl.constexpr, READ_OUT: tl.constexpr, PACKED: tl.constexpr = False,
):  # fmt: skip
    # out[l, n] = sum over the group's heads of w[l] v[l] S: dB from x and dS with w = exp(a_last - a[l]), or with
    # READ_OUT dC from dy and hin with w = exp(a[l]), each head's d/da[l] = <dy[l], y[l]> = <C[l], t[l]> beside
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    rl = tl.program_id(2) * BL + tl.arange(0, BL)
    rp = tl.arange(0, P)
    rn = tl.arange(0, N)
    srow = bc
    krow = (bc * G + g) * L + rl if PACKED else (bc * L + rl) * G + g
    if READ_OUT:
        ct = tl.load(c_ptr + krow[:, None] * N + rn[None, :])
    acc = tl.zeros((BL, N), dtype=tl.float32)
    for q in range(0, H // G):
        h = g * (H // G) + q
        a = tl.load(acum_ptr + (bc * L + rl) * H + h)
        if not READ_OUT:
            a = tl.load(acum_ptr + (bc * L + L - 1) * H + h) - a
        e = tl.exp(a.to(tl.float32))
        st = tl.load(s_ptr + (srow * H + h) * (P * N) + rp[:, None] * N + rn[None, :])  # [P, N]
        v = tl.load(v_ptr + ((bc * L + rl[:, None]) * H + h) * P + rp[None, :]) * e[:, None]
        t = tl.dot(v, st, input_precision=PREC)
        acc += t
        if READ_OUT:
            tl.store(dacum_ptr + (bc * L + rl) * H + h, tl.sum(ct * t, axis=1))
    tl.store(out_ptr + krow[:, None] * N + rn[None, :], acc)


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
        hin = tl.load(hin_ptr + ((b * chunks + c) * H + h) * PN + r)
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


def _dims(x, B, packed):
    *_, length, heads, head_dim = x.shape
    groups = B.size(2 if packed else 3)
    return {"L": length, "H": heads, "G": groups, "P": head_dim, "N": B.size(-1), "BL": _BL, "PREC": _PREC}


def _project(state, K):
    # One ieee cuBLAS product per chunk and group, applying the same K to all of the group's heads at once.
    b, c, g, length, n = K.shape
    with torch.autocast("cuda", enabled=False):
        return torch.bmm(state.view(b * c * g, -1, n), K.view(b * c * g, length, n).transpose(1, 2))


class _SSDInter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, acum, B, C, y_diag, owner, residual, hidden, D, replay, gram):
        batch, chunks, length, heads, head_dim = x.shape
        joint = gram is not None
        dims = _dims(x, B, joint)
        groups, state = dims["G"], dims["N"]
        pn = head_dim * state
        if length % _OUT_BL or state % _OUT_BL or heads % groups or pn % _BLK or (owner is not None and batch != 1):
            raise ValueError(f"x {tuple(x.shape)} a {tuple(a.shape)} B {tuple(B.shape)}")
        x, B, C = x.contiguous(), B.contiguous(), C.contiguous()
        if not joint:
            y_diag = y_diag.contiguous()
        ctx.residual_shape = None if residual is None else residual.shape
        if replay:
            y, hin, final = replay["y"], replay["hin"], replay["final"]
            ctx.save_for_backward(x, acum, B, C, hin, owner, gram)
            ctx.mark_non_differentiable(final)
            return y, final
        s = torch.empty(batch, chunks, heads, head_dim, state, device=x.device, dtype=torch.float32)
        _head_sum[(batch * chunks, heads)](
            x, acum, B, s, **dims, FROM_LAST=True, PACKED=joint, num_warps=_WARPS, num_stages=_STAGES
        )
        hin = torch.empty_like(s)
        final = torch.empty(batch, heads, head_dim, state, device=x.device, dtype=torch.float32)
        owned = owner is not None
        _pass_fwd[(batch, heads, pn // _BLK)](
            s, acum, owner if owned else s, hin, final, chunks, L=length, H=heads, PN=pn, BLK=_BLK, OWNED=owned
        )
        del s
        skip = hidden is not None
        flat, D = (dense_rows(hidden), D.float().contiguous()) if skip else (y_diag, None)
        if joint:
            y = joint_apply(x, acum, gram, _project(hin, C), flat, D)
        else:
            y = torch.empty_like(x)
            out = dims | {"BL": _OUT_BL}
            _out_fwd[(batch * chunks, heads, length // _OUT_BL)](
                C, acum, hin, y_diag, flat, D if skip else flat, y, chunks, flat.stride(0), **out, SKIP=skip,
                num_warps=_OUT_WARPS, num_stages=_OUT_STAGES,
            )  # fmt: skip
        if replay is not None:
            replay.update(y=y.detach(), hin=hin.detach(), final=final.detach())
        ctx.save_for_backward(x, acum, B, C, hin, owner, gram)
        ctx.mark_non_differentiable(final)
        return y, final

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _dfinal):
        x, acum, B, C, hin, owner, gram = ctx.saved_tensors
        batch, chunks, length, heads, head_dim = x.shape
        joint = gram is not None
        dims = _dims(x, B, joint)
        groups, state = dims["G"], dims["N"]
        pn = head_dim * state
        dy = dy.contiguous()
        f32 = {"device": x.device, "dtype": torch.float32}
        dh = torch.empty(batch, chunks, heads, head_dim, state, **f32)
        _head_sum[(batch * chunks, heads)](
            dy, acum, C, dh, **dims, FROM_LAST=False, PACKED=joint, num_warps=_WARPS, num_stages=_STAGES
        )
        dC = torch.empty_like(C)
        dacum = torch.empty(batch, chunks, length, heads, **f32)
        _group_sum[(batch * chunks, groups, length // _BL)](
            dy, acum, hin, dC, C, dacum, chunks, **dims, READ_OUT=True, PACKED=joint, num_warps=_WARPS
        )
        ds = torch.empty_like(dh)
        dlast = torch.empty(batch, chunks, heads, pn // _BLK, **f32)
        owned = owner is not None
        _pass_bwd[(batch, heads, pn // _BLK)](
            dh, acum, owner if owned else dh, hin, ds, dlast, chunks, L=length, H=heads, PN=pn, BLK=_BLK, OWNED=owned
        )
        del dh
        # Consume ds for dB first. On the group-folded path it and its projection can each be 768 MiB;
        # ds is dead before allocating dx, and the projection before allocating dG.
        dB = torch.empty_like(B)
        _group_sum[(batch * chunks, groups, length // _BL)](
            x, acum, ds, dB, x, x, chunks, **dims, READ_OUT=False, PACKED=joint, num_warps=_WARPS, num_stages=_STAGES
        )
        w = torch.empty(batch, chunks, length, heads, **f32)
        if joint and torch.get_float32_matmul_precision() == "highest":
            product = _project(ds, B)
            del ds
            dx = joint_apply(dy, acum, gram, product, x, None, w)
            del product
        else:
            # Even a caller enabling TF32 between forward and backward doesn't get a reduced-precision dx.
            rows = B.transpose(2, 3).contiguous() if joint else B
            dx = torch.empty_like(x)
            out = dims | {"BL": _OUT_BL}
            _state_bwd_dx[(batch * chunks, heads, length // _OUT_BL)](
                rows, x, acum, ds, dx, w, **out, num_warps=_OUT_WARPS, num_stages=_OUT_STAGES
            )
            if joint:
                dx.add_(_apply(dy, acum, gram, transpose=True))
        # d/dA_cum[l] is the read-out's r[l] minus the state's w[l]; the chunk's last row also takes the sum of w and the
        # passing's. So d/da[k] = sum_{l >= k} r[l] + sum_{l < k} w[l] + the passing's: the two sums of w that the
        # suffix form subtracts cancel, so the prefix is shifted, never taken as cumsum(w) - w.
        da = dacum.flip(2).cumsum(2).flip(2) + F.pad(w.cumsum(2)[:, :, :-1], (0, 0, 1, 0))
        dresidual = None if ctx.residual_shape is None else dy.view(ctx.residual_shape)
        da = da + dlast.sum(-1)[:, :, None]
        dG = None
        if joint:
            dG, da_diag = gram_grads(dy, x, acum, gram)
            da = da + da_diag
        return dx, da, None, dB, dC, None if joint else dy, None, dresidual, None, None, None, dG


def ssd_inter(
    x: torch.Tensor,
    a: torch.Tensor,
    acum: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    y_diag: torch.Tensor | None,
    chunk_owner: torch.Tensor | None = None,
    skip: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    replay: dict | None = None,
    gram: torch.Tensor | None = None,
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
    einsums copy their permuted operands.

    With ``gram [b,c,g,l,l]`` (the per-group C B^T), B and C are packed as ``[b,c,g,l,n]``. The read-out
    computes the diagonal in place of taking ``y_diag``; its backward also returns the score gradient to gram.
    ``replay``, if provided, is one reentrant checkpoint frame's slot for this call. Its first (no-grad) pass
    retains only the scan output and the states needed to skip the read-out during recompute."""
    residual, hidden, D = skip or (None, None, None)
    if skip is not None:
        hidden, D = hidden.detach(), D.detach()
    return _SSDInter.apply(x, a, acum, B, C, y_diag, chunk_owner, residual, hidden, D, replay, gram)
