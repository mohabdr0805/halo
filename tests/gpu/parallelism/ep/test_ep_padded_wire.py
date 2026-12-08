#!/usr/bin/env python
"""DeepEP elastic wire padding when ``hidden % 256 != 0``: keeping ``wire_hidden`` across grouped-GEMM permute and
unpermute matches the sliced copy path on outputs, input/expert/router grads, zero tail and empty routes."""

from __future__ import annotations

import math

import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.capacity import padded_wire_hidden
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.runtime.collectives import barrier
from tests.common.distributed import world_max, world_min
from tests.common.harness import gpu_test_main, record_check
from tests.common.memory import cleanup_memory
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

SEED = 42
BATCH, SEQ = 2, 16
# Same math on real columns; DeepEP combine reduction order across ranks can differ by bf16 rounding.
REL_TOL = 1e-3


def _build_model(hidden: int, device: torch.device, *, checkpointed: bool, empty_rank: bool) -> NemotronHForCausalLM:
    torch.manual_seed(SEED)
    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "hidden_size": hidden,
            "moe_latent_size": None,
            "moe_intermediate_size": 128,
            "moe_shared_expert_intermediate_size": 128,
            "layers_block_type": ["moe", "moe"],
            "use_cache": False,
        }
    )
    model = NemotronHForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    apply_family_patches(model.config, None)
    pc = ParallelismConfig(ep_size=2, use_grouped_gemm=True, ep_buffer_backend="elastic")
    model = apply_ep_layers(model, pc.ep_config())
    if empty_rank:
        with torch.no_grad():
            for _, layer in named_ep_layers(model):
                bias = layer.gate.e_score_correction_bias
                bias[: layer.experts_per_rank] = 1e4
                bias[layer.experts_per_rank :] = -1e4
    if checkpointed:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _rel_err(got: torch.Tensor | None, ref: torch.Tensor | None) -> float:
    if got is None and ref is None:
        return 0.0
    if got is None or ref is None:
        return math.inf
    if torch.count_nonzero(got) == 0 and torch.count_nonzero(ref) == 0:
        return 0.0
    return float(fro_rel_err(got, ref))


def _clone_grad(param: torch.Tensor) -> torch.Tensor | None:
    return None if param.grad is None else param.grad.detach().clone()


def _step(
    model: NemotronHForCausalLM,
    x_data: torch.Tensor,
    probe: torch.Tensor,
    *,
    keep_padded: bool,
    hidden: int,
) -> dict:
    layers = [layer for _, layer in named_ep_layers(model)]
    wire = padded_wire_hidden(hidden)
    pad_events: list[tuple[int, bool]] = []
    tail_nonzero = 0
    recv_shapes: list[tuple[int, int]] = []
    unread_flags: list[bool] = []
    orig_pads, orig_computes, orig_unreads = [], [], []

    for layer in layers:
        backend = layer.dispatcher.backend
        assert isinstance(backend, _ElasticBackend)
        backend._keep_padded_recv = keep_padded
        layer._expert_kernels_warmed = False

        orig_pad = backend._pad
        orig_pads.append((backend, orig_pad))

        def wrapped_pad(t, _orig=orig_pad):
            nonlocal tail_nonzero
            out = _orig(t)
            if out.shape[-1] != wire or not out.is_contiguous():
                tail_nonzero += 1
            else:
                tail_nonzero += int(torch.count_nonzero(out[..., hidden:]).item())
            pad_events.append((t.shape[-1], out is not t))
            return out

        backend._pad = wrapped_pad

        orig_compute = layer._compute_experts
        orig_computes.append((layer, orig_compute))

        def wrapped_compute(tokens, *args, _orig=orig_compute, **kwargs):
            recv_shapes.append((tokens.shape[0], tokens.shape[-1]))
            return _orig(tokens, *args, **kwargs)

        layer._compute_experts = wrapped_compute

        orig_unread = layer._expert_output_is_unread
        orig_unreads.append((layer, orig_unread))

        def wrapped_unread(_orig=orig_unread):
            flag = _orig()
            unread_flags.append(flag)
            return flag

        layer._expert_output_is_unread = wrapped_unread

    try:
        model.zero_grad(set_to_none=True)
        x = x_data.detach().clone().requires_grad_(True)
        out = model.model(inputs_embeds=x, use_cache=False).last_hidden_state
        (out.float() * probe).sum().backward()
        grads = {"input": _clone_grad(x)}
        for idx, layer in enumerate(layers):
            grads[f"l{idx}.up_proj"] = _clone_grad(layer.up_proj)
            grads[f"l{idx}.down_proj"] = _clone_grad(layer.down_proj)
            grads[f"l{idx}.router"] = _clone_grad(layer.gate.weight)
            grads[f"l{idx}.shared_up"] = _clone_grad(layer.shared_experts.up_proj.weight)
            grads[f"l{idx}.shared_down"] = _clone_grad(layer.shared_experts.down_proj.weight)
    finally:
        for backend, orig in orig_pads:
            backend._pad = orig
        for layer, orig in orig_computes:
            layer._compute_experts = orig
        for layer, orig in orig_unreads:
            layer._expert_output_is_unread = orig

    return {
        "out": out.detach().clone(),
        "grads": grads,
        "pad_events": pad_events,
        "tail_nonzero": tail_nonzero,
        "recv_shapes": recv_shapes,
        "unread_flags": unread_flags,
        "ep_rank": layers[0].ep_rank,
        "num_layers": len(layers),
    }


def _verify_case(ctx, hidden: int, *, checkpointed: bool, empty_rank: bool) -> None:
    wire = padded_wire_hidden(hidden)
    assert wire > hidden, f"expected padded wire width > {hidden}, got {wire}"
    model = _build_model(hidden, ctx.device, checkpointed=checkpointed, empty_rank=empty_rank)
    try:
        gen = torch.Generator(device=ctx.device).manual_seed(SEED + ctx.rank + hidden)
        x = torch.randn(BATCH, SEQ, hidden, generator=gen, device=ctx.device, dtype=torch.bfloat16)
        probe = torch.randn(BATCH, SEQ, hidden, generator=gen, device=ctx.device, dtype=torch.float32)

        padded = _step(model, x, probe, keep_padded=True, hidden=hidden)
        sliced = _step(model, x, probe, keep_padded=False, hidden=hidden)

        worst_out = world_max(_rel_err(padded["out"], sliced["out"]), ctx.device)
        worst_grad = world_max(
            max(_rel_err(padded["grads"][k], sliced["grads"][k]) for k in padded["grads"]), ctx.device
        )
        worst_tail = world_max(float(padded["tail_nonzero"]), ctx.device)
        # Every combine_forward and dispatch_backward receives width==wire and must skip copying in _pad.
        wire_events = [copied for width, copied in padded["pad_events"] if width == wire]
        hidden_events = [copied for width, copied in padded["pad_events"] if width == hidden]
        pad_contract_bad = float(
            not (
                len(wire_events) == 2 * padded["num_layers"]
                and all(not copied for copied in wire_events)
                and len(hidden_events) == 2 * padded["num_layers"]
                and all(copied for copied in hidden_events)
            )
        )
        pad_contract_bad = world_max(pad_contract_bad, ctx.device)
        width_bad = world_max(float(any(w != wire for _, w in padded["recv_shapes"])), ctx.device)

        log(
            f"hidden={hidden}->{wire} ckpt={checkpointed} empty={empty_rank}: "
            f"out_err={worst_out:.2e} grad_err={worst_grad:.2e} tail_nz={int(worst_tail)}"
        )
        always_grad = (
            "input",
            *(f"l{i}.{k}" for i in range(padded["num_layers"]) for k in ("router", "shared_up", "shared_down")),
        )
        if not (empty_rank and padded["ep_rank"] != 0):
            always_grad += tuple(f"l{i}.{k}" for i in range(padded["num_layers"]) for k in ("up_proj", "down_proj"))
        missing_grad = world_max(float(any(padded["grads"][k] is None for k in always_grad)), ctx.device)
        assert missing_grad == 0.0, f"missing required gradients on rank {padded['ep_rank']}"
        assert worst_out <= REL_TOL, f"output rel err {worst_out:.2e} > {REL_TOL}"
        assert worst_grad <= REL_TOL, f"grad rel err {worst_grad:.2e} > {REL_TOL}"
        assert worst_tail == 0.0, f"non-zero or non-contiguous wire tail ({int(worst_tail)})"
        assert pad_contract_bad == 0.0, f"unexpected _pad copy events: {padded['pad_events']}"
        assert width_bad == 0.0, f"expected wire width {wire} in _compute_experts, got {padded['recv_shapes']}"

        if checkpointed:
            want_unread = [False] * padded["num_layers"] + [True] * padded["num_layers"]
            if empty_rank and padded["ep_rank"] != 0:
                want_unread = []  # empty rank takes _compute_experts_loop (0 tokens)
            unread_bad = world_max(float(padded["unread_flags"] != want_unread), ctx.device)
            assert unread_bad == 0.0, f"unread_flags {padded['unread_flags']} != {want_unread}"

        if empty_rank:
            rows = [r for r, _ in padded["recv_shapes"]]
            on_r0 = padded["ep_rank"] == 0
            r0_min = world_min(float(min(rows)) if on_r0 else math.inf, ctx.device)
            other_max = world_max(0.0 if on_r0 else float(max(rows)), ctx.device)
            assert r0_min > 0 and other_max == 0, f"empty route failed: r0_min={r0_min}, other_max={other_max}"
    finally:
        for _, layer in named_ep_layers(model):
            layer.dispatcher.destroy(free_buffer=True)
        del model
        cleanup_memory()
        barrier()


@gpu_test_main(min_world_size=2, exact_world_size=2, prefix="ep_padded_wire")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "padded_320_uncheckpointed", lambda: _verify_case(ctx, 320, checkpointed=False, empty_rank=False)
    )
    record_check(
        checks, "padded_320_checkpointed", lambda: _verify_case(ctx, 320, checkpointed=True, empty_rank=False)
    )
    record_check(
        checks, "padded_320_empty_uncheckpointed", lambda: _verify_case(ctx, 320, checkpointed=False, empty_rank=True)
    )
    record_check(
        checks, "padded_320_empty_checkpointed", lambda: _verify_case(ctx, 320, checkpointed=True, empty_rank=True)
    )
    record_check(
        checks, "padded_2688_uncheckpointed", lambda: _verify_case(ctx, 2688, checkpointed=False, empty_rank=False)
    )
    record_check(
        checks, "padded_2688_checkpointed", lambda: _verify_case(ctx, 2688, checkpointed=True, empty_rank=False)
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
