#!/usr/bin/env python
"""Fused MoE permute/unpermute kernels match an fp64 ``index_add_`` reference, forward and backward.

Kernels walk sentinel-padded ``inv_map`` instead of materializing ``[recv_N, top_k, H]``, so cases cover sentinel
slots, token-less rows and empty dispatch.
"""

import torch

from halo.kernels import moe_permute
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import (
    MoEUnreadExpertOutput,
    MoEWeightedUnpermute,
    build_inv_map,
    gather_reduce_rows,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))
# A bf16 result accumulated in fp32 is the exact result rounded once; rounding a partial sum to bf16 lands 1.4x-1.7x
# that floor at dense routings.
BF16_FLOOR_RATIO_MAX = 1.1
# (tokens, top_k, hidden, fraction of the top_k slots that hold a row)
ROUTINGS = ((517, 8, 2816, 0.5), (64, 4, 100, 1.0), (33, 8, 1025, 0.1))


def _routing(n_tokens: int, top_k: int, n_sorted: int, generator: torch.Generator):
    slots = torch.arange(n_tokens, device="cuda").repeat_interleave(top_k)
    token_idx = slots[torch.randperm(slots.numel(), generator=generator, device="cuda")[:n_sorted]]
    return token_idx, build_inv_map(token_idx, n_tokens, top_k)


def _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol):
    out = MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)
    out.backward(grad)
    ref_out = expert_out.detach().double().requires_grad_(True)
    ref_w = weights.detach().double().requires_grad_(True)
    expected = torch.zeros(n_tokens, expert_out.shape[1], dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, ref_out * ref_w.unsqueeze(-1))
    expected.backward(grad.double())
    for got, want in ((out, expected.detach()), (expert_out.grad, ref_out.grad), (weights.grad, ref_w.grad)):
        assert max_abs_rel_err(got, want) < tol
        if got.dtype == torch.bfloat16:
            floor = fro_rel_err(want.to(torch.bfloat16), want)
            assert fro_rel_err(got, want) <= BF16_FLOOR_RATIO_MAX * floor, (fro_rel_err(got, want), floor)


def test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill):
    generator = torch.Generator(device="cuda").manual_seed(n_tokens)
    n_sorted = int(n_tokens * top_k * fill)
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol)


def test_an_unread_expert_output_keeps_its_gradients():
    """Without the projection's output, the gradients of its input and weight stay bit for bit, and that of the routing
    weight, read off the projection's backward, is as far from fp64 as the one read off the bf16 output."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    experts, per_expert, width, hidden, top_k = 4, 512, 1856, 2688, 6
    n_sorted = experts * per_expert
    n_tokens = n_sorted // top_k + 1
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    offs = torch.arange(1, experts + 1, device="cuda", dtype=torch.int32) * per_expert
    draw = {"generator": generator, "device": "cuda", "dtype": torch.bfloat16}
    h = torch.randn(n_sorted, width, **draw).relu().square()
    bank = torch.randn(experts, width, hidden, **draw) / width**0.5
    weights = torch.rand(n_sorted, **draw) * 0.5 + 0.01
    grad = torch.randn(n_tokens, hidden, **draw) * 1e-3

    def run(unread, dtype=torch.bfloat16):
        leaves = [t.to(dtype, copy=True).requires_grad_(True) for t in (h, bank, weights)]
        if unread:
            out = MoEUnreadExpertOutput.apply(leaves[0], leaves[1], offs, leaves[2], token_idx, n_tokens)
        elif dtype == torch.float64:
            rows = torch.cat([x @ w for x, w in zip(leaves[0].chunk(experts), leaves[1], strict=True)])
            out = rows.new_zeros(n_tokens, hidden).index_add(0, token_idx, rows * leaves[2].unsqueeze(-1))
        else:
            rows = grouped_mm(leaves[0], leaves[1], offs=offs)
            out = MoEWeightedUnpermute.apply(rows, leaves[2], token_idx, inv_map)
        return torch.autograd.grad(out, leaves, grad.to(dtype))

    exact, read, unread = run(False, torch.float64), run(False), run(True)
    assert torch.equal(unread[0], read[0]) and torch.equal(unread[1], read[1])
    ours, reference = fro_rel_err(unread[2], exact[2]), fro_rel_err(read[2], exact[2])
    log(f"routing weight gradient against fp64: {reference:.2e} read, {ours:.2e} unread")
    assert ours < 2 * reference, (ours, reference)


def test_an_unread_expert_output_keeps_the_router_logit_gradient():
    """A routing weight of exactly zero gets a zero gradient off the projection's backward where the exact one isn't
    zero, but the sigmoid that gives it has no slope there, so its logit's gradient is zero on both paths. Tiny weights
    keep theirs as close to fp64 as the read path."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    experts, per_expert, width, hidden, top_k = 2, 256, 256, 512, 4
    n_sorted = experts * per_expert
    n_tokens = n_sorted // top_k + 1
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    offs = torch.arange(1, experts + 1, device="cuda", dtype=torch.int32) * per_expert
    draw = {"generator": generator, "device": "cuda", "dtype": torch.bfloat16}
    h = torch.randn(n_sorted, width, **draw).relu().square()
    bank = torch.randn(experts, width, hidden, **draw) / width**0.5
    grad = torch.randn(n_tokens, hidden, **draw) * 1e-3
    logits = torch.randn(n_sorted, generator=generator, device="cuda") * 2
    zero, tiny = torch.arange(0, n_sorted, 7, device="cuda"), torch.arange(3, n_sorted, 7, device="cuda")
    logits[zero], logits[tiny] = -200.0, -60.0  # fp32 sigmoid: exactly zero, and about 9e-27

    def run(unread, dtype=torch.float32):
        h_, bank_ = (t.to(torch.float64 if dtype == torch.float64 else torch.bfloat16) for t in (h, bank))
        z = logits.to(dtype, copy=True).requires_grad_(True)
        weights = torch.sigmoid(z).to(h_.dtype)
        if unread:
            out = MoEUnreadExpertOutput.apply(h_, bank_, offs, weights, token_idx, n_tokens)
        elif dtype == torch.float64:
            rows = torch.cat([x @ w for x, w in zip(h_.chunk(experts), bank_, strict=True)])
            out = rows.new_zeros(n_tokens, hidden).index_add(0, token_idx, rows * weights.unsqueeze(-1))
        else:
            rows = grouped_mm(h_, bank_, offs=offs)
            out = MoEWeightedUnpermute.apply(rows, weights, token_idx, inv_map)
        (dz,) = torch.autograd.grad(out, z, grad.to(out.dtype))
        return dz

    exact, read, unread = run(False, torch.float64), run(False), run(True)
    assert torch.count_nonzero(read[zero]) == 0 and torch.count_nonzero(unread[zero]) == 0
    for rows in (slice(None), tiny):
        ours, reference = fro_rel_err(unread[rows], exact[rows]), fro_rel_err(read[rows], exact[rows])
        log(f"router logit gradient against fp64: {reference:.2e} read, {ours:.2e} unread")
        assert ours < 2 * reference, (ours, reference)


def test_an_unread_expert_output_keeps_the_gradient_through_the_router():
    """The routing of Nemotron-H (sigmoid, top-6 of 8 by a biased score, renormalized and scaled by 2.5, cast to the
    experts' dtype) in front of the unread expert output: its logit gradient is as close to fp64 as the read path's."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    experts, top_k, n_tokens, width, hidden, scale = 8, 6, 512, 256, 512, 2.5
    draw = {"generator": generator, "device": "cuda"}
    logits = torch.randn(n_tokens, experts, **draw) * 2
    bias = torch.randn(experts, **draw) * 0.1
    idx = torch.topk(logits.sigmoid() + bias, top_k, dim=-1, sorted=False)[1]
    order = idx.flatten().argsort(stable=True)
    token_idx = (torch.arange(n_tokens, device="cuda").repeat_interleave(top_k))[order]
    inv_map = build_inv_map(token_idx, n_tokens, top_k)
    offs = torch.bincount(idx.flatten(), minlength=experts).cumsum(0).to(torch.int32)
    h = torch.randn(n_tokens * top_k, width, **draw, dtype=torch.bfloat16).relu().square()
    bank = torch.randn(experts, width, hidden, **draw, dtype=torch.bfloat16) / width**0.5
    grad = torch.randn(n_tokens, hidden, **draw, dtype=torch.bfloat16) * 1e-3

    def run(unread, dtype=torch.float32):
        h_, bank_ = (t.to(torch.float64 if dtype == torch.float64 else torch.bfloat16) for t in (h, bank))
        z = logits.to(dtype, copy=True).requires_grad_(True)
        w = z.sigmoid().gather(1, idx)
        weights = (w / (w.sum(-1, keepdim=True) + 1e-20) * scale).flatten()[order].to(h_.dtype)
        if unread:
            out = MoEUnreadExpertOutput.apply(h_, bank_, offs, weights, token_idx, n_tokens)
        elif dtype == torch.float64:
            ends = offs.tolist()
            rows = torch.cat([h_[a:b] @ bank_[e] for e, (a, b) in enumerate(zip([0, *ends[:-1]], ends, strict=True))])
            out = rows.new_zeros(n_tokens, hidden).index_add(0, token_idx, rows * weights.unsqueeze(-1))
        else:
            out = MoEWeightedUnpermute.apply(grouped_mm(h_, bank_, offs=offs), weights, token_idx, inv_map)
        (dz,) = torch.autograd.grad(out, z, grad.to(out.dtype))
        return dz

    exact, read, unread = run(False, torch.float64), run(False), run(True)
    ours, reference = fro_rel_err(unread, exact), fro_rel_err(read, exact)
    log(f"logit gradient through the router against fp64: {reference:.2e} read, {ours:.2e} unread")
    assert ours < 2 * reference, (ours, reference)


def test_weighted_unpermute_takes_strided_inputs():
    """The backward kernel indexes saved tensors with unit strides, so it needs contiguous copies, and reads the
    incoming gradient at its own row stride."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    n_tokens, top_k, hidden = 257, 8, 704
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    wide_out = torch.randn(n_sorted, 2 * hidden, generator=generator, device="cuda").requires_grad_(True)
    wide_w = torch.rand(n_sorted, 2, generator=generator, device="cuda").requires_grad_(True)
    expert_out, weights = wide_out[:, :hidden], wide_w[:, 0]
    expert_out.retain_grad()
    weights.retain_grad()
    assert not expert_out.is_contiguous() and not weights.is_contiguous()
    grad = torch.randn(n_tokens, hidden + 64, generator=generator, device="cuda")[:, :hidden]
    assert grad.stride() == (hidden + 64, 1)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, 1e-5)


def test_one_backward_compile_serves_every_gradient_row_stride():
    """Training hands the backward a row-strided view of the padded transport buffer; a new binary would compile inside
    the dispatch-combine span."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)
    token_idx, inv_map = _routing(64, 2, 128, generator)

    def run(row_stride: int) -> None:
        expert_out = torch.randn(128, 360, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weights = torch.rand(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn(64, row_stride, device="cuda", dtype=torch.bfloat16)[:, :360]
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map).backward(grad)

    kernel.device_caches.clear()
    run(360)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for row_stride in (384, 361, 3072):
        run(row_stride)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row stride compiled a new binary"


def test_gather_reduce_sums_only_real_rows():
    src = torch.arange(1, 7, device="cuda", dtype=torch.float32).unsqueeze(-1).expand(6, 3).contiguous()
    inv_map = torch.tensor([[0, 3], [5, 6], [6, 6]], device="cuda")  # 6 == len(src): sentinel.
    out = gather_reduce_rows(src, inv_map)
    torch.testing.assert_close(out[:, 0], torch.tensor([1.0 + 4.0, 6.0, 0.0], device="cuda"))


def test_gather_reduce_takes_a_strided_weight():
    """The kernel indexes the weight with a unit stride, so a strided weight must reach it as a contiguous copy."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    n_tokens, top_k, hidden = 65, 4, 300
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    src = torch.randn(n_sorted, hidden, generator=generator, device="cuda")
    weight = torch.rand(n_sorted, 3, generator=generator, device="cuda")[:, 1]
    assert not weight.is_contiguous()
    expected = torch.zeros(n_tokens, hidden, dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, src.double() * weight.double().unsqueeze(-1))
    assert max_abs_rel_err(gather_reduce_rows(src, inv_map, weight), expected) < 1e-5


def test_empty_dispatch():
    inv_map = torch.zeros(0, 8, dtype=torch.long, device="cuda")
    out = MoEWeightedUnpermute.apply(
        torch.zeros(0, 16, device="cuda"),
        torch.zeros(0, device="cuda"),
        torch.zeros(0, dtype=torch.long, device="cuda"),
        inv_map,
    )
    assert out.shape == (0, 16)


def test_weights_needing_no_grad_keep_no_expert_outputs(dtype):
    """The backward neither keeps nor reads expert outputs, writes the same gradient bit for bit, and runs the
    weight-gradient case's binary."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(1)
    n_tokens, top_k, hidden = 129, 8, 1100
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    runs = {}
    for weights_need_grad in (True, False):
        eo, w = expert_out.clone().requires_grad_(True), weights.clone().requires_grad_(weights_need_grad)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = MoEWeightedUnpermute.apply(eo, w, token_idx, inv_map)
        out.backward(grad)
        runs[weights_need_grad] = (sum(t.numel() * t.element_size() for t in saved), eo.grad)
        if weights_need_grad:
            compiled = len(kernel.device_caches[torch.cuda.current_device()][0])
    (full_bytes, full_grad), (saved_bytes, expert_grad) = runs[True], runs[False]
    assert saved_bytes == full_bytes - expert_out.numel() * expert_out.element_size()
    assert torch.equal(expert_grad, full_grad)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == compiled, (
        "the frozen-weight backward compiled a binary of its own"
    )


def test_one_compile_serves_every_row_count():
    """The sorted-row count changes every step; its class (1, a multiple of 16, neither) must not select a new
    binary."""
    kernel = moe_permute._gather_reduce_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)

    def run(n_tokens: int) -> None:
        token_idx, inv_map = _routing(n_tokens, 2, n_tokens * 2, generator)
        expert_out = torch.randn(n_tokens * 2, 256, device="cuda", dtype=torch.bfloat16)
        weights = torch.rand(n_tokens * 2, device="cuda", dtype=torch.bfloat16)
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)

    kernel.device_caches.clear()  # Start from an empty cache, whatever earlier checks compiled.
    run(8)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for n_tokens in (1, 3, 17, 24, 513):
        run(n_tokens)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="moe_permute", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for n_tokens, top_k, hidden, fill in ROUTINGS:
            record_check(
                checks,
                f"weighted_unpermute_matches_index_add[{dtype}-{n_tokens}x{top_k}x{hidden}]",
                lambda: test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill),
            )
    record_check(
        checks, "an_unread_expert_output_keeps_its_gradients", test_an_unread_expert_output_keeps_its_gradients
    )
    record_check(
        checks,
        "an_unread_expert_output_keeps_the_router_logit_gradient",
        test_an_unread_expert_output_keeps_the_router_logit_gradient,
    )
    record_check(
        checks,
        "an_unread_expert_output_keeps_the_gradient_through_the_router",
        test_an_unread_expert_output_keeps_the_gradient_through_the_router,
    )
    record_check(checks, "weighted_unpermute_takes_strided_inputs", test_weighted_unpermute_takes_strided_inputs)
    for dtype, _ in DTYPE_TOLS:
        record_check(
            checks,
            f"weights_needing_no_grad_keep_no_expert_outputs[{dtype}]",
            lambda: test_weights_needing_no_grad_keep_no_expert_outputs(dtype),
        )
    record_check(checks, "gather_reduce_sums_only_real_rows", test_gather_reduce_sums_only_real_rows)
    record_check(checks, "gather_reduce_takes_a_strided_weight", test_gather_reduce_takes_a_strided_weight)
    record_check(checks, "empty_dispatch", test_empty_dispatch)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(
        checks,
        "one_backward_compile_serves_every_gradient_row_stride",
        test_one_backward_compile_serves_every_gradient_row_stride,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
