#!/usr/bin/env python
"""The router's logits against ``F.linear`` and an fp64 copy, under Nemotron-H's sigmoid routing and under gradients
the picks do not cover: the forward and ``dw`` bit for bit, ``dx`` within what torch's own backward loses to fp64."""

from unittest import mock

import torch
import torch.nn.functional as F

from halo.kernels import router_linear as kernels
from halo.kernels.router_linear import router_linear
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# Lightning's router: hidden width, experts, picks and scaling.
HIDDEN, EXPERTS, TOP_K, SCALE = 2688, 128, 6, 2.5
# ``dx`` holds under this or ``STOCK_ERROR_RATIO`` times what torch's backward loses against fp64, whichever is larger.
FLOOR = 2e-6
STOCK_ERROR_RATIO = 1.5
# What ``dx`` taken from the picks alone must miss the bound by on a gradient they do not cover.
CONTROL_MARGIN = 10.0


def _inputs(tokens: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=gen)
    w = torch.randn(EXPERTS, HIDDEN, device="cuda", generator=gen) * HIDDEN**-0.5
    bias = torch.randn(EXPERTS, device="cuda", generator=gen) * 0.1
    r = torch.randn(tokens, TOP_K, device="cuda", generator=gen)
    return x, w, bias, r


def _route(logits: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nemotron-H's: picks on the biased sigmoid, weights from the unbiased one, renormalized and scaled."""
    scores = logits.sigmoid()
    idx = torch.topk(scores + bias, TOP_K, dim=-1, sorted=False)[1]
    weights = scores.gather(1, idx)
    return idx, weights / weights.sum(dim=-1, keepdim=True) * SCALE


def _grads(x, w, bias, r, *, kernel: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, w = x.clone().requires_grad_(), w.clone().requires_grad_()
    if kernel:
        logits, picks = router_linear(x, w)
        picks.idx, weights = _route(logits, bias)
    else:
        logits = F.linear(x, w)
        _, weights = _route(logits, bias)
    (weights * r).sum().backward()
    return logits.detach(), x.grad, w.grad


def test_routed_gradient_matches_fp64(tokens: int) -> None:
    x, w, bias, r = _inputs(tokens)
    logits, dx, dw = _grads(x, w, bias, r, kernel=True)
    ref_logits, ref_dx, ref_dw = _grads(x, w, bias, r, kernel=False)
    assert torch.equal(logits, ref_logits), "forward differs from F.linear"
    assert torch.equal(dw, ref_dw), "dw differs from torch's"
    _, wide_dx, _ = _grads(x.double(), w.double(), bias.double(), r.double(), kernel=False)
    bound = max(FLOOR, STOCK_ERROR_RATIO * fro_rel_err(ref_dx, wide_dx))
    err = fro_rel_err(dx, wide_dx)
    assert err < bound, f"dx {err:.2e} against fp64, bound {bound:.2e}"


def _dense_case(tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, w, _, _ = _inputs(tokens, seed=1)
    gen = torch.Generator(device="cuda").manual_seed(2)
    g = torch.randn(tokens, EXPERTS, device="cuda", generator=gen)
    return x, w, g


def _dx_with_picks(x, w, g, idx) -> torch.Tensor:
    x = x.clone().requires_grad_()
    logits, picks = router_linear(x, w)
    picks.idx = idx
    logits.backward(g)
    return x.grad


def test_any_picks_give_the_full_product() -> None:
    """A dense gradient, and picks that repeat, fall outside the experts or are missing."""
    tokens = 1025
    x, w, g = _dense_case(tokens)
    wide = g.double() @ w.double()
    bound = max(FLOOR, STOCK_ERROR_RATIO * fro_rel_err(g @ w, wide))
    gen = torch.Generator(device="cuda").manual_seed(3)
    random = torch.randint(0, EXPERTS, (tokens, TOP_K), device="cuda", generator=gen)
    repeated = random[:, :1].expand(-1, TOP_K).contiguous()
    outside = random.clone()
    outside[:, 0], outside[:, 1] = -1, EXPERTS
    for name, idx in (("random", random), ("repeated", repeated), ("outside", outside), ("none", None)):
        err = fro_rel_err(_dx_with_picks(x, w, g, idx), wide)
        assert err < bound, f"{name}: dx {err:.2e} against fp64, bound {bound:.2e}"


def test_picks_alone_miss_a_dense_gradient() -> None:
    """The fixture above catches a ``dx`` that trusts the picks: summing only them misses by far more than the bound."""
    tokens = 1025
    x, w, g = _dense_case(tokens)
    wide = g.double() @ w.double()
    idx = torch.topk(g.abs(), TOP_K, dim=-1)[1]
    picked_only = torch.zeros_like(g).scatter_(1, idx, g.gather(1, idx)) @ w
    bound = max(FLOOR, STOCK_ERROR_RATIO * fro_rel_err(g @ w, wide))
    err = fro_rel_err(picked_only, wide)
    assert err > CONTROL_MARGIN * bound, f"picks alone {err:.2e}, bound {bound:.2e}"


def test_repeats_bitwise() -> None:
    x, w, bias, r = _inputs(8192)
    first = _grads(x, w, bias, r, kernel=True)
    second = _grads(x, w, bias, r, kernel=True)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_small_counts_take_torch() -> None:
    x, w, _, _ = _inputs(kernels._MIN_TOKENS - 1)
    logits, _ = router_linear(x.requires_grad_(), w)
    assert type(logits.grad_fn).__name__ != "_RouterLinearBackward"
    x, w, _, _ = _inputs(kernels._MIN_TOKENS)
    logits, _ = router_linear(x.requires_grad_(), w)
    assert type(logits.grad_fn).__name__ == "_RouterLinearBackward"


def test_no_tokens() -> None:
    x = torch.empty(0, HIDDEN, device="cuda", requires_grad=True)
    w = torch.randn(EXPERTS, HIDDEN, device="cuda", requires_grad=True)
    logits, picks = router_linear(x, w)
    picks.idx = torch.empty(0, TOP_K, dtype=torch.long, device="cuda")
    logits.sum().backward()
    assert x.grad.shape == x.shape and not w.grad.any()


def test_kernel_compiles_once_across_token_counts() -> None:
    before = len(kernels._dx_kernel.device_caches[torch.cuda.current_device()][0])
    for tokens in (3, 700, 4096):
        x, w, bias, r = _inputs(tokens)
        _grads(x, w, bias, r, kernel=True)
    after = len(kernels._dx_kernel.device_caches[torch.cuda.current_device()][0])
    assert after - before <= 1, f"{after - before} compilations"


@gpu_test_main(exact_world_size=1, prefix="router_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "small_counts", test_small_counts_take_torch)
    # The rest runs the kernel at every token count.
    mock.patch.object(kernels, "_MIN_TOKENS", 0).start()
    record_check(checks, "matches_fp64[1]", lambda: test_routed_gradient_matches_fp64(1))
    record_check(checks, "matches_fp64[1025]", lambda: test_routed_gradient_matches_fp64(1025))
    record_check(checks, "matches_fp64[8192]", lambda: test_routed_gradient_matches_fp64(8192))
    record_check(checks, "any_picks", test_any_picks_give_the_full_product)
    record_check(checks, "negative_control", test_picks_alone_miss_a_dense_gradient)
    record_check(checks, "repeatable", test_repeats_bitwise)
    record_check(checks, "no_tokens", test_no_tokens)
    record_check(checks, "one_compile", test_kernel_compiles_once_across_token_counts)
    return {"checks": checks}


if __name__ == "__main__":
    run()
