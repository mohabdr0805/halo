#!/usr/bin/env python
"""DeepEP's ``hidden % 256`` transport padding: a wrong width feeds the FFN garbage columns silently. GptOss's 2880
pads to 3072; the EP correctness tests all run models whose hidden divides 256."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.capacity import DEEPEP_HIDDEN_ALIGN
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, build_inv_map

# The first pads (GptOss), the rest already conform.
GPTOSS_HIDDEN = 2880


class _StubDispatcher:
    def __init__(self, hidden_dim: int, *, grouped_gemm: bool = True):
        self.hidden_dim = hidden_dim
        self.ep_config = SimpleNamespace(grouped_gemm_enabled=grouped_gemm)


def _backend(hidden_dim: int, *, grouped_gemm: bool = True) -> _ElasticBackend:
    return _ElasticBackend(_StubDispatcher(hidden_dim, grouped_gemm=grouped_gemm))


@pytest.mark.parametrize(
    ("hidden", "expected"),
    [
        (GPTOSS_HIDDEN, 3072),  # 2880 -> 11.25 blocks -> 12.
        (256, 256),
        (1, 256),
        (255, 256),
        (257, 512),  # One element over a block boundary costs a whole block.
    ],
)
def test_the_wire_width_rounds_up_to_a_whole_number_of_blocks(hidden, expected):
    backend = _backend(hidden)
    assert backend._padded_hidden == expected
    assert backend._padded_hidden % DEEPEP_HIDDEN_ALIGN == 0
    assert backend._padded_hidden >= hidden, "the wire must never be NARROWER than the real hidden"


@pytest.mark.parametrize("hidden", [GPTOSS_HIDDEN, 255])
def test_a_non_conforming_hidden_takes_the_padding_branch(hidden):
    assert _backend(hidden)._needs_pad is True


def test_a_conforming_hidden_skips_the_padding_branch():
    assert _backend(256)._needs_pad is False


def test_pad_then_slice_returns_the_original_tensor_exactly():
    torch.manual_seed(0)
    backend = _backend(GPTOSS_HIDDEN)
    tokens = torch.randn(37, GPTOSS_HIDDEN, dtype=torch.bfloat16)

    wire = backend._pad(tokens)
    assert wire.shape == (37, 3072), f"wire width wrong: {tuple(wire.shape)}"

    back = backend._slice(wire)
    assert back.shape == tokens.shape
    assert torch.equal(back, tokens), "the pad/slice round trip changed the payload"


def test_slicing_a_wire_tensor_drops_only_the_padding():
    """The leading real columns."""
    backend = _backend(GPTOSS_HIDDEN)
    wire = torch.arange(3072, dtype=torch.float32).repeat(4, 1)
    sliced = backend._slice(wire)
    assert sliced.shape == (4, GPTOSS_HIDDEN)
    assert torch.equal(sliced[0], torch.arange(GPTOSS_HIDDEN, dtype=torch.float32))


def test_the_slice_is_a_row_strided_view_not_a_copy():
    """The receive side hands back a view of the padded wire buffer, with no copy per transport call."""
    backend = _backend(GPTOSS_HIDDEN)
    padded = backend._pad(torch.randn(5, GPTOSS_HIDDEN))
    sliced = backend._slice(padded)
    assert sliced.stride() == (padded.shape[-1], 1)
    assert sliced.data_ptr() == padded.data_ptr()


def test_the_pad_columns_are_zero_whatever_the_allocator_returned():
    """A recycled block's stale values must not reach the wire."""
    backend = _backend(GPTOSS_HIDDEN)
    tokens = torch.randn(7, GPTOSS_HIDDEN)
    padded = backend._pad(tokens)
    assert torch.equal(padded[:, :GPTOSS_HIDDEN], tokens)
    assert torch.count_nonzero(padded[:, GPTOSS_HIDDEN:]) == 0


def test_a_conforming_hidden_is_passed_through_untouched():
    """Identity, so conforming models pay nothing."""
    backend = _backend(4096)
    tokens = torch.randn(11, 4096)
    assert backend._pad(tokens) is tokens
    assert backend._slice(tokens) is tokens


@pytest.mark.parametrize("shape", [(1, GPTOSS_HIDDEN), (0, GPTOSS_HIDDEN), (3, 5, GPTOSS_HIDDEN)])
def test_the_round_trip_holds_for_the_shapes_a_dispatch_produces(shape):
    """A single token, a rank that received none, and the topk-expanded 3-D layout."""
    backend = _backend(GPTOSS_HIDDEN)
    tokens = torch.randn(*shape, dtype=torch.bfloat16)
    back = backend._slice(backend._pad(tokens))
    assert back.shape == tokens.shape
    assert torch.equal(back, tokens)


def test_a_contiguous_wire_width_tensor_passes_through_pad_untouched():
    """Explicit wire-width outputs from gather-reduce skip the copy without inspecting storage."""
    backend = _backend(GPTOSS_HIDDEN)
    wire = torch.zeros(7, backend.wire_hidden, dtype=torch.bfloat16)
    assert backend._pad(wire) is wire
    assert _backend(GPTOSS_HIDDEN, grouped_gemm=False).wire_hidden == GPTOSS_HIDDEN


def test_padded_recv_skips_pad_copies_on_combine_forward_and_dispatch_backward(monkeypatch):
    """End-to-end dispatch -> permute -> unpermute -> combine with grouped GEMM keeps wire width across both
    gather-reduce kernels and hands ``combine_forward`` / ``dispatch_backward`` contiguous zero-tailed tensors."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    hidden, num_experts, top_k, n_tokens = 12, 3, 2, 9
    disp = SimpleNamespace(
        hidden_dim=hidden,
        num_experts=num_experts,
        _noop=False,
        ep_config=SimpleNamespace(grouped_gemm_enabled=True),
    )
    backend = _ElasticBackend(disp)
    wire = backend.wire_hidden
    assert wire > hidden

    pad_copies = []
    orig_pad = backend._pad

    def tracking_pad(t):
        out = orig_pad(t)
        pad_copies.append((tuple(t.shape), out is not t))
        return out

    monkeypatch.setattr(backend, "_pad", tracking_pad)

    class _FakeElasticBuffer:
        def dispatch(self, x, *, topk_idx=None, topk_weights=None, handle=None, **_kwargs):
            assert x.shape[-1] == wire and x.is_contiguous()
            assert torch.count_nonzero(x[:, hidden:]) == 0
            if handle is None:
                counts = torch.bincount(topk_idx.flatten(), minlength=num_experts).tolist()
                handle = SimpleNamespace(num_recv_tokens_per_expert_list=counts)
            return x.clone(), topk_idx, topk_weights, handle, None

        def combine(self, x, *, handle, topk_weights=None, **_kwargs):
            assert x.shape[-1] == wire and x.is_contiguous()
            assert torch.count_nonzero(x[:, hidden:]) == 0
            return x.clone(), topk_weights, None

    backend._arena = SimpleNamespace(buffer=_FakeElasticBuffer(), capacity=n_tokens)
    backend._resolved_num_sms = 1
    disp.backend = backend

    torch.manual_seed(7)
    x = torch.randn(n_tokens, hidden, dtype=torch.float64, requires_grad=True)
    topk_idx = torch.randint(0, num_experts, (n_tokens, top_k))
    topk_w = torch.rand(n_tokens, top_k, dtype=torch.float64, requires_grad=True)
    recv_x, recv_idx, recv_w, handle, _ = ep_dispatcher.DeepEPDispatchFunction.apply(x, topk_idx, topk_w, disp)
    assert recv_x.shape == (n_tokens, wire)

    order = recv_idx.flatten().argsort(stable=True)
    token_idx = torch.arange(n_tokens).repeat_interleave(top_k)[order]
    inv_map = build_inv_map(token_idx, n_tokens, top_k)
    gathered = MoEGatherPermute.apply(recv_x, token_idx, inv_map, hidden)
    assert gathered.shape == (n_tokens * top_k, hidden)
    unpermuted = MoEWeightedUnpermute.apply(
        gathered * 2.0, recv_w.flatten()[order].to(x.dtype), token_idx, inv_map, wire
    )
    assert unpermuted.shape == (n_tokens, wire)
    out = ep_dispatcher.DeepEPCombineFunction.apply(unpermuted, recv_w, handle, disp)
    assert out.shape == (n_tokens, hidden)

    grad_out = torch.randn(n_tokens, hidden, dtype=torch.float64)
    out.backward(grad_out)

    # dispatch_forward copied (9, 12); combine_forward skipped (9, 256);
    # combine_backward copied (9, 12); dispatch_backward skipped (9, 256).
    assert pad_copies == [
        ((n_tokens, hidden), True),
        ((n_tokens, wire), False),
        ((n_tokens, hidden), True),
        ((n_tokens, wire), False),
    ]
    ref_scale = 2.0 * topk_w.detach().float().to(x.dtype).sum(dim=-1, keepdim=True)
    assert torch.allclose(out.detach(), x.detach() * ref_scale)
    assert torch.allclose(x.grad, grad_out * ref_scale)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
