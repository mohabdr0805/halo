#!/usr/bin/env python
"""Grouped Triton sum-of-squares kernel matches an fp64 reference on CUDA across EP-like buckets, odd sizes,
unaligned views, empty buckets, multi-batch (>512) tensor lists, and NaN/Inf isolation, with deterministic reruns
and automatic fallback to ``torch._foreach_norm`` for non-contiguous or unsupported-dtype tensors."""

import torch

from halo.kernels import grad_norm
from halo.kernels.grad_norm import _MAX_TENSORS_PER_LAUNCH, grouped_bucket_norm_sq
from halo.trainers.parallelism.grad_clipping import bucketed_grad_norm_sq, local_grad_norm_sq
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

REL_TOL = 1e-5


def _fp64_sq(shards: list[torch.Tensor]) -> float:
    return sum(t.double().pow(2).sum().item() for t in shards if t.numel() > 0)


def _assert_matches_fp64(got: list[torch.Tensor], buckets: list[list[torch.Tensor]], label: str) -> None:
    for idx, (val, shards) in enumerate(zip(got, buckets, strict=True)):
        ref = _fp64_sq(shards)
        assert val.shape == () and val.dtype == torch.float32 and val.is_cuda, (label, idx, val.shape, val.dtype)
        if ref == 0.0:
            assert val.item() == 0.0, f"{label}[{idx}]: expected 0.0, got {val.item()}"
        else:
            rel = abs(val.item() - ref) / ref
            assert rel < REL_TOL, f"{label}[{idx}]: got={val.item():.8g} ref={ref:.8g} rel={rel:.2e}"


def test_real_bucket_shapes_match_fp64(dtype: torch.dtype):
    """Large expert-like banks, replicated projections, and many small FSDP-like shards in one pass."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    expert = [torch.randn(16, 256, 256, generator=gen, device="cuda", dtype=dtype) * 1e-2 for _ in range(8)]
    replicated = [torch.randn(128, 256, generator=gen, device="cuda", dtype=dtype) * 1e-2 for _ in range(12)] + [
        torch.randn(512, 512, generator=gen, device="cuda", dtype=dtype) * 1e-2 for _ in range(8)
    ]
    fsdp = [torch.randn(1024, generator=gen, device="cuda", dtype=dtype) * 1e-2 for _ in range(80)] + [
        torch.randn(131072, generator=gen, device="cuda", dtype=dtype) * 1e-2 for _ in range(12)
    ]
    buckets = [expert, replicated, fsdp]
    got = grouped_bucket_norm_sq(buckets, device="cuda")
    _assert_matches_fp64(got, buckets, f"real_buckets[{dtype}]")
    for idx, (val, shards) in enumerate(zip(got, buckets, strict=True)):
        foreach_val = local_grad_norm_sq(shards, device="cuda")
        rel = abs(val.item() - foreach_val.item()) / foreach_val.item()
        assert rel < REL_TOL, f"vs _foreach_norm[{dtype}][{idx}]: rel={rel:.2e}"
    log(f"  real_buckets[{dtype}]: {sum(len(b) for b in buckets)} tensors matched fp64 and _foreach_norm")


def test_mixed_bf16_and_fp32_match_fp64():
    """Buckets mixing bf16 and fp32 tensors accumulate both dtype passes cleanly."""
    gen = torch.Generator(device="cuda").manual_seed(1)
    buckets = [
        [
            torch.randn(8192, generator=gen, device="cuda", dtype=torch.bfloat16),
            torch.randn(5000, generator=gen, device="cuda", dtype=torch.float32),
        ],
        [
            torch.randn(129, generator=gen, device="cuda", dtype=torch.float32),
            torch.randn(70000, generator=gen, device="cuda", dtype=torch.bfloat16),
        ],
        [torch.randn(4096, generator=gen, device="cuda", dtype=torch.bfloat16)],
    ]
    got = grouped_bucket_norm_sq(buckets, device="cuda")
    _assert_matches_fp64(got, buckets, "mixed_bf16_fp32")


def test_odd_sizes_and_unaligned_views(dtype: torch.dtype):
    """Sub-block, block-boundary, tile-boundary, and non-16B-aligned views alongside aligned tensors."""
    gen = torch.Generator(device="cuda").manual_seed(2)
    odd_sizes = (1, 7, 13, 255, 257, 4095, 4096, 4097, 65535, 65537)
    base_a = torch.randn(5000, generator=gen, device="cuda", dtype=dtype)
    base_b = torch.randn(70000, generator=gen, device="cuda", dtype=dtype)
    unaligned_a = base_a[1:]
    unaligned_b = base_b[1:]
    assert unaligned_a.data_ptr() % 16 != 0 and unaligned_b.data_ptr() % 16 != 0, (
        "premise: sliced views must test the unaligned (ALIGNED=False) path"
    )
    buckets = [
        [torch.randn(n, generator=gen, device="cuda", dtype=dtype) for n in odd_sizes[:5]] + [unaligned_a],
        [torch.randn(n, generator=gen, device="cuda", dtype=dtype) for n in odd_sizes[5:]] + [unaligned_b],
        [torch.randn(3, generator=gen, device="cuda", dtype=dtype)],
    ]
    got = grouped_bucket_norm_sq(buckets, device="cuda")
    _assert_matches_fp64(got, buckets, f"odd_and_unaligned[{dtype}]")


def test_empty_buckets_and_zero_size_tensors():
    """Empty buckets and 0-element tensors return exact 0.0 with distinct storages."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    buckets = [
        [
            torch.empty(0, device="cuda", dtype=torch.bfloat16),
            torch.randn(1024, generator=gen, device="cuda", dtype=torch.bfloat16),
        ],
        [],
        [torch.empty(0, 16, device="cuda", dtype=torch.bfloat16)],
    ]
    got = grouped_bucket_norm_sq(buckets, device="cuda")
    _assert_matches_fp64(got, buckets, "partial_empty")
    assert got[0].data_ptr() != got[1].data_ptr() != got[2].data_ptr()

    all_empty = grouped_bucket_norm_sq([[], [torch.empty(0, device="cuda", dtype=torch.bfloat16)], []], device="cuda")
    assert all(val.item() == 0.0 for val in all_empty)
    assert all_empty[0].data_ptr() != all_empty[1].data_ptr() != all_empty[2].data_ptr()


def test_more_than_512_tensors_chunks_batches(dtype: torch.dtype):
    """Lists past ``_MAX_TENSORS_PER_LAUNCH`` (512) split cleanly across multiple launches."""
    gen = torch.Generator(device="cuda").manual_seed(4)
    total_tensors = _MAX_TENSORS_PER_LAUNCH + 88
    buckets: list[list[torch.Tensor]] = [[], [], []]
    for i in range(total_tensors):
        n = 64 + (i % 7) * 513
        buckets[i % 3].append(torch.randn(n, generator=gen, device="cuda", dtype=dtype) * 0.1)
    got = grouped_bucket_norm_sq(buckets, device="cuda")
    _assert_matches_fp64(got, buckets, f"over_512[{dtype}]")


def test_rerun_determinism():
    """No atomics: repeated calls on the same inputs write identical bits."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    buckets = [
        [torch.randn(16, 256, 256, generator=gen, device="cuda", dtype=torch.bfloat16) for _ in range(6)],
        [torch.randn(32768, generator=gen, device="cuda", dtype=torch.bfloat16) for _ in range(20)],
        [torch.randn(4097, generator=gen, device="cuda", dtype=torch.float32) for _ in range(15)],
    ]
    first = grouped_bucket_norm_sq(buckets, device="cuda")
    second = grouped_bucket_norm_sq(buckets, device="cuda")
    for idx, (a, b) in enumerate(zip(first, second, strict=True)):
        assert torch.equal(a, b), f"rerun determinism failed on bucket {idx}: {a.item()!r} vs {b.item()!r}"


def test_nan_and_inf_stay_isolated_per_bucket():
    """A non-finite element poisons only its own bucket so the step guard sees it without corrupting peers."""
    gen = torch.Generator(device="cuda").manual_seed(6)
    clean_a = [torch.randn(5000, generator=gen, device="cuda", dtype=torch.bfloat16)]
    clean_c = [torch.randn(5000, generator=gen, device="cuda", dtype=torch.bfloat16)]

    bad_nan = torch.randn(5000, generator=gen, device="cuda", dtype=torch.bfloat16)
    bad_nan[1234] = float("nan")
    got_nan = grouped_bucket_norm_sq([clean_a, [bad_nan], clean_c], device="cuda")
    assert torch.isnan(got_nan[1])
    _assert_matches_fp64([got_nan[0], got_nan[2]], [clean_a, clean_c], "nan_clean_peers")

    bad_inf = torch.randn(5000, generator=gen, device="cuda", dtype=torch.bfloat16)
    bad_inf[77] = float("inf")
    got_inf = grouped_bucket_norm_sq([[bad_inf], clean_a, clean_c], device="cuda")
    assert torch.isinf(got_inf[0])
    _assert_matches_fp64([got_inf[1], got_inf[2]], [clean_a, clean_c], "inf_clean_peers")


def test_bucketed_grad_norm_sq_fallback_with_non_contiguous_and_fp16():
    """Non-contiguous views and fp16 tensors fall back to ``_foreach_norm`` and add into the grouped totals."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    non_contig = torch.randn(64, 128, generator=gen, device="cuda", dtype=torch.bfloat16).t()
    assert not non_contig.is_contiguous()
    fp16_grad = torch.randn(4096, generator=gen, device="cuda", dtype=torch.float16) * 0.1
    buckets = {
        "expert": [torch.randn(16, 128, 128, generator=gen, device="cuda", dtype=torch.bfloat16), non_contig],
        "fsdp_full": [torch.randn(8192, generator=gen, device="cuda", dtype=torch.float32)],
        "other": [torch.randn(2048, generator=gen, device="cuda", dtype=torch.bfloat16), fp16_grad],
        "dp": [torch.randn(4097, generator=gen, device="cuda", dtype=torch.bfloat16)],
        "tp1d": [],
        "tp2d": [],
    }
    got = bucketed_grad_norm_sq(buckets, device="cuda")
    for name, shards in buckets.items():
        ref = _fp64_sq(shards)
        if ref == 0.0:
            assert got[name].item() == 0.0
        else:
            rel = abs(got[name].item() - ref) / ref
            assert rel < REL_TOL, f"bucket {name}: got={got[name].item():.8g} ref={ref:.8g} rel={rel:.2e}"
    assert got["tp1d"].data_ptr() != got["tp2d"].data_ptr()


def test_one_compile_serves_varying_tensor_counts():
    """Active grad counts change on steps with empty expert banks and must not recompile either kernel."""
    kernels = (grad_norm._grouped_norm_sq_kernel, grad_norm._reduce_partials_kernel)
    gen = torch.Generator(device="cuda").manual_seed(8)
    device = torch.cuda.current_device()
    grouped_bucket_norm_sq(
        [[torch.randn(4096, generator=gen, device="cuda", dtype=torch.bfloat16) for _ in range(10)], [], []],
        device="cuda",
    )
    warm = tuple(len(k.device_caches[device][0]) for k in kernels)
    for count in (1, 17, 64, 257, 378):
        grouped_bucket_norm_sq(
            [[torch.randn(128, generator=gen, device="cuda", dtype=torch.bfloat16) for _ in range(count)], [], []],
            device="cuda",
        )
    assert tuple(len(k.device_caches[device][0]) for k in kernels) == warm, (
        "varying tensor count or CTA count recompiled a grouped grad-norm kernel"
    )


@gpu_test_main(exact_world_size=1, prefix="grouped_grad_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float32):
        tag = "bf16" if dtype == torch.bfloat16 else "fp32"
        record_check(
            checks, f"real_bucket_shapes_match_fp64[{tag}]", lambda d=dtype: test_real_bucket_shapes_match_fp64(d)
        )
        record_check(
            checks, f"odd_sizes_and_unaligned_views[{tag}]", lambda d=dtype: test_odd_sizes_and_unaligned_views(d)
        )
        record_check(
            checks, f"more_than_512_tensors[{tag}]", lambda d=dtype: test_more_than_512_tensors_chunks_batches(d)
        )
    record_check(checks, "mixed_bf16_and_fp32_match_fp64", test_mixed_bf16_and_fp32_match_fp64)
    record_check(checks, "empty_buckets_and_zero_size_tensors", test_empty_buckets_and_zero_size_tensors)
    record_check(checks, "rerun_determinism", test_rerun_determinism)
    record_check(checks, "nan_and_inf_stay_isolated_per_bucket", test_nan_and_inf_stay_isolated_per_bucket)
    record_check(
        checks,
        "bucketed_grad_norm_sq_fallback_non_contiguous_and_fp16",
        test_bucketed_grad_norm_sq_fallback_with_non_contiguous_and_fp16,
    )
    record_check(checks, "one_compile_serves_varying_tensor_counts", test_one_compile_serves_varying_tensor_counts)
    return {"checks": checks}


if __name__ == "__main__":
    run()
