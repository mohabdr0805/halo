"""Grouped Triton sum-of-squares kernel (``halo/kernels/grad_norm.py``): verified against fp64 under
``TRITON_INTERPRET=1`` on real-bucket shapes, edge cases, and NaN/Inf isolation, plus ``sm_90`` 128-bit load PTX
and ``grad_clipping.bucketed_grad_norm_sq`` dispatch/fallback gates."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import grad_norm
from halo.trainers.parallelism import grad_clipping
from tests.common.repo import probe_findings

_MARKER = "GROUPED_GRAD_NORM_FINDINGS:"
_INTERPRET_PROBE = f"""
import math
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import grad_norm

findings = []
# TRITON_INTERPRET runs the kernel on CPU; relax the CUDA check for this probe only.
grad_norm.can_use_grouped_norm = lambda t: (
    t.dtype in grad_norm._SUPPORTED_DTYPES and t.is_contiguous() and t.data_ptr() % t.element_size() == 0
)

def check_case(name, buckets, *, tol=1e-5):
    got = grad_norm.grouped_bucket_norm_sq(buckets, device="cpu")
    got_again = grad_norm.grouped_bucket_norm_sq(buckets, device="cpu")
    for slot, (a, b) in enumerate(zip(got, got_again, strict=True)):
        if not torch.equal(a, b) and not (math.isnan(a.item()) and math.isnan(b.item())):
            findings.append(f"{{name}}[{{slot}}]: non-deterministic {{a.item()}} vs {{b.item()}}")
    for slot, shards in enumerate(buckets):
        ref = sum(t.double().pow(2).sum().item() for t in shards if t.numel())
        val = got[slot].item()
        if math.isnan(ref):
            if not math.isnan(val):
                findings.append(f"{{name}}[{{slot}}]: expected NaN, got {{val}}")
        elif math.isinf(ref):
            if not math.isinf(val):
                findings.append(f"{{name}}[{{slot}}]: expected Inf, got {{val}}")
        elif ref == 0.0:
            if val != 0.0:
                findings.append(f"{{name}}[{{slot}}]: expected 0.0, got {{val}}")
        else:
            rel = abs(val - ref) / ref
            if rel >= tol:
                findings.append(f"{{name}}[{{slot}}]: rel err {{rel:.3e}} >= {{tol}} (got={{val}}, ref={{ref}})")

torch.manual_seed(0)
# 1. Real-bucket mix: a few large expert-like tensors, many small tensors, zero-size tensors, sub-block & odd sizes.
# Use smaller tile/CTA constants so the persistent loop exercises multiple tiles per CTA on CPU quickly.
grad_norm._BLOCK_SIZE = 256
grad_norm._BLOCKS_PER_TILE = 4
grad_norm._TILE_ELEMS = grad_norm._BLOCK_SIZE * grad_norm._BLOCKS_PER_TILE
grad_norm._MAX_CTAS = 8
grad_norm._MAX_TENSORS_PER_LAUNCH = 32

expert = [
    torch.randn(4, 32, 24, dtype=torch.bfloat16) * 2.0,
    torch.randn(4, 24, 32, dtype=torch.bfloat16) * 0.5,
    torch.empty(0, 16, dtype=torch.bfloat16),
]
fsdp_full = [torch.randn(n, dtype=torch.bfloat16) for n in (1, 7, 13, 255, 256, 257, 1025, 2100)] + [
    torch.randn(n, dtype=torch.float32) for n in (5, 300, 1024)
]
other = [torch.randn(19, 17, dtype=torch.bfloat16) for _ in range(12)] + [
    torch.randn(500, dtype=torch.bfloat16)[1:],  # 2-byte aligned (not 16-byte aligned)
]
check_case("real_bucket_mix", [expert, fsdp_full, other])

# 2. Empty buckets and all-zero-size tensors.
check_case("all_empty", [[], [torch.empty(0, dtype=torch.bfloat16)], []])
check_case("one_bucket_only", [[], [torch.randn(13, dtype=torch.bfloat16)], []])

# 3. More tensors than _MAX_TENSORS_PER_LAUNCH (tests multi-batch accumulation).
grad_norm._MAX_TENSORS_PER_LAUNCH = 8
many = [[torch.randn(17 + i, dtype=torch.bfloat16) for i in range(10)] for _ in range(3)]
check_case("multi_batch", many)

# 4. NaN and Inf stay isolated in their own bucket.
nan_t = torch.randn(300, dtype=torch.bfloat16)
nan_t[123] = float("nan")
inf_t = torch.randn(300, dtype=torch.bfloat16)
inf_t[17] = float("inf")
check_case("nan_isolation", [[torch.randn(300, dtype=torch.bfloat16)], [nan_t], [torch.randn(300, dtype=torch.bfloat16)]])
check_case("inf_isolation", [[inf_t], [torch.randn(300, dtype=torch.bfloat16)], [torch.randn(300, dtype=torch.bfloat16)]])

print({_MARKER!r} + "|".join(findings))
"""


def test_grouped_grad_norm_matches_fp64_under_triton_interpreter():
    findings = probe_findings(_INTERPRET_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize(("dtype_str", "expected_v4"), [("*bf16", 2), ("*fp32", 4)], ids=["bf16", "fp32"])
def test_sm90_ptx_emits_128bit_vectorized_loads(dtype_str, expected_v4):
    """Full aligned blocks must lower to 128-bit ``ld.global.v4`` loads on Hopper."""
    target = GPUTarget("cuda", 90, 32)
    src = ASTSource(
        fn=grad_norm._grouped_norm_sq_kernel,
        signature={
            "base_ptr": dtype_str,
            "index_table": "*i64",
            "partials_ptr": "*fp32",
            "num_tensors": "i32",
            "total_tiles": "i32",
            "num_ctas": "i32",
        },
        constexprs={
            "ALIGNED": True,
            "TABLE_SIZE": grad_norm._MAX_TENSORS_PER_LAUNCH,
            "BLOCKS_PER_TILE": grad_norm._BLOCKS_PER_TILE,
            "BLOCK_SIZE": grad_norm._BLOCK_SIZE,
        },
        attrs={(0,): [["tt.divisibility", 16]]},
    )
    compiled = triton.compile(src, target=target, options={"num_warps": grad_norm._NUM_WARPS})
    assert compiled.asm["ptx"].count("ld.global.v4") == expected_v4


def test_bucketed_grad_norm_sq_falls_back_on_cpu_and_unsupported_tensors(monkeypatch):
    """CPU, non-contiguous, and non-bf16/fp32 tensors stay on ``local_grad_norm_sq``."""
    called = []
    monkeypatch.setattr(grad_clipping, "grouped_bucket_norm_sq", lambda *a, **kw: called.append(a))

    buckets = {
        "expert": [torch.randn(8, 8, dtype=torch.bfloat16)],
        "fsdp_full": [torch.randn(8, 8, dtype=torch.float32).t()],
        "other": [torch.randn(8, dtype=torch.float16)],
        "tp1d": [],
        "tp2d": [],
        "dp": [],
    }
    got = grad_clipping.bucketed_grad_norm_sq(buckets, device="cpu")
    assert not called, "CPU tensors must stay on torch._foreach_norm"
    for name, shards in buckets.items():
        ref = grad_clipping.local_grad_norm_sq(shards, device="cpu")
        assert torch.equal(got[name], ref)
    # Empty buckets must not alias the same tensor (in-place all_reduce mutates each bucket independently).
    assert got["tp1d"].data_ptr() != got["tp2d"].data_ptr() != got["dp"].data_ptr()


def test_bucketed_grad_norm_sq_dispatches_eligible_cuda_tensors_in_groups_of_three(monkeypatch):
    """Eligible bf16/fp32 CUDA tensors share one grouped pass per 3 buckets; ineligible ones add via fallback."""

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _cuda(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.as_subclass(_FakeCudaTensor)

    grouped_calls: list[list[list[torch.Tensor]]] = []

    def _fake_grouped(bucket_lists, *, device):
        grouped_calls.append(bucket_lists)
        return [
            torch.tensor(sum(t.float().pow(2).sum().item() for t in shards), device=device, dtype=torch.float32)
            for shards in bucket_lists
        ]

    monkeypatch.setattr(grad_clipping, "grouped_bucket_norm_sq", _fake_grouped)
    torch.manual_seed(1)
    t_exp = _cuda(torch.randn(16, dtype=torch.bfloat16))
    t_fsdp = _cuda(torch.randn(16, dtype=torch.float32))
    t_other_bf16 = _cuda(torch.randn(16, dtype=torch.bfloat16))
    t_other_fp16 = _cuda(torch.randn(16, dtype=torch.float16))  # unsupported dtype -> fallback
    t_dp = _cuda(torch.randn(16, dtype=torch.bfloat16))

    assert grad_clipping.can_use_grouped_norm(t_exp)
    assert grad_clipping.can_use_grouped_norm(t_fsdp)
    assert not grad_clipping.can_use_grouped_norm(t_other_fp16)
    assert not grad_clipping.can_use_grouped_norm(_cuda(torch.randn(4, 4, dtype=torch.bfloat16).t()))

    buckets = {
        "expert": [t_exp],
        "fsdp_full": [t_fsdp],
        "other": [t_other_bf16, t_other_fp16],
        "dp": [t_dp],
        "tp1d": [],
        "tp2d": [],
    }
    got = grad_clipping.bucketed_grad_norm_sq(buckets, device="cpu")
    assert len(grouped_calls) == 2, "4 non-empty buckets should chunk into 3 + 1 grouped passes"
    assert [len(c) for c in grouped_calls] == [3, 1]
    for name, shards in buckets.items():
        ref = sum(t.double().pow(2).sum().item() for t in shards)
        assert got[name].item() == pytest.approx(ref, rel=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
