"""A reentrant recompute skips the last projections of Nemotron-H's Mamba, MoE and attention blocks, and every gradient
stays the bit it was. Any other pass runs them whole."""

import functools
import threading

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.models import unread_projection
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.models import TINY_NEMOTRON_H_CONFIG

TOKENS = 24
LAYERS = {"mamba": 0, "moe": 1, "attention": 2}
# Mamba's out_proj, attention's o_proj, the MoE's shared down_proj and the latent projection back.
SKIPPED = {"mamba": 1, "moe": 2, "attention": 1}


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    apply_nemotron_h_patches()
    monkeypatch.setattr(unread_projection, "MIN_TOKENS", 1)


@pytest.fixture
def skips(monkeypatch) -> list[nn.Linear]:
    """Every projection that ran without its value."""
    seen, stock = [], unread_projection._UnreadLinear.forward

    def forward(ctx, x, weight):
        seen.append(weight)
        return stock(ctx, x, weight)

    monkeypatch.setattr(unread_projection._UnreadLinear, "forward", staticmethod(forward))
    return seen


def _block(kind: str, dtype: torch.dtype) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(0)
    config = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=LAYERS[kind])
    generator = torch.Generator().manual_seed(1)
    for param in block.parameters():
        nn.init.normal_(param, std=0.1, generator=generator)
    return block.to(dtype).train()


def _grads(kind: str, dtype: torch.dtype, *, scoped: bool, use_reentrant: bool = True, prepare=None) -> dict:
    block = _block(kind, dtype)
    if prepare is not None:
        prepare(block)
    run = functools.partial(checkpoint, use_reentrant=use_reentrant)
    block.gradient_checkpointing = True
    block._gradient_checkpointing_func = scoped_checkpoint_func(run) if scoped else run
    generator = torch.Generator().manual_seed(2)
    hidden = torch.randn(2, TOKENS, block.config.hidden_size, generator=generator, dtype=dtype, requires_grad=True)
    output = block(hidden, position_ids=torch.arange(TOKENS)[None])
    output.float().pow(2).sum().backward()
    grads = {name: param.grad for name, param in block.named_parameters() if param.grad is not None}
    return {"output": output.detach(), "hidden": hidden.grad, **grads}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("kind", LAYERS)
def test_the_skip_changes_no_gradient(kind, dtype, skips):
    whole = _grads(kind, dtype, scoped=False)
    assert not skips, "a checkpoint with no scope skipped a projection"
    skipped = _grads(kind, dtype, scoped=True)
    assert len(skips) == SKIPPED[kind]
    assert whole.keys() == skipped.keys()
    for name, value in whole.items():
        assert torch.equal(value, skipped[name]), name


@pytest.mark.parametrize("kind", LAYERS)
def test_a_non_reentrant_recompute_runs_whole(kind, skips):
    _grads(kind, torch.float32, scoped=True, use_reentrant=False)
    assert not skips


def test_an_outer_checkpoint_skips_nothing(skips):
    """Inside another layer's recompute a block's output is the next block's input."""
    first, second = _block("mamba", torch.float32), _block("attention", torch.float32)
    position_ids = torch.arange(TOKENS)[None]
    hidden = torch.randn(1, TOKENS, first.config.hidden_size, requires_grad=True)
    run = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))
    output = run(lambda states: second(first(states), position_ids=position_ids), hidden)
    output.pow(2).sum().backward()
    assert not skips


def test_another_thread_gets_the_value(skips):
    """The projection is replaced on the module for the recompute; a call from another thread computes its value."""
    same = []

    def call_from_a_thread(mixer, args):
        x = torch.ones(1, 3, mixer.out_proj.in_features)
        thread = threading.Thread(
            target=lambda: same.append(torch.equal(mixer.out_proj(x), F.linear(x, mixer.out_proj.weight)))
        )
        thread.start()
        thread.join()

    _grads(
        "mamba",
        torch.float32,
        scoped=True,
        prepare=lambda block: block.mixer.register_forward_pre_hook(call_from_a_thread),
    )
    assert len(skips) == SKIPPED["mamba"]
    assert same == [True, True]  # the first pass and the recompute


def test_a_short_row_runs_whole(skips, monkeypatch):
    monkeypatch.setattr(unread_projection, "MIN_TOKENS", 2 * TOKENS + 1)
    _grads("mamba", torch.float32, scoped=True)
    assert not skips


def test_a_replaced_projection_runs_whole(skips):
    """A subclass of the linear, an adapter's or a quantized layer's, has its own forward."""

    class Doubled(nn.Linear):
        def forward(self, x):
            return 2 * super().forward(x)

    def replace(block):
        block.mixer.out_proj.__class__ = Doubled

    whole = _grads("mamba", torch.float32, scoped=False, prepare=replace)
    replaced = _grads("mamba", torch.float32, scoped=True, prepare=replace)
    assert not skips
    for name, value in whole.items():
        assert torch.equal(value, replaced[name]), name


@pytest.mark.parametrize(
    ("kind", "path", "kept"),
    [("mamba", "mixer.out_proj", 0), ("mamba", "mixer", 0), ("moe", "mixer", 0), ("moe", "mixer.shared_experts", 1)],
)
def test_a_projection_under_a_hook_runs_whole(kind, path, kept, skips):
    """A forward hook reads the output, so it sees the same values in both passes and its gradient stays."""

    def hooked(block):
        block.get_submodule(path).register_forward_hook(lambda module, args, output: output.square())

    whole = _grads(kind, torch.float32, scoped=False, prepare=hooked)
    skipped = _grads(kind, torch.float32, scoped=True, prepare=hooked)
    assert len(skips) == kept
    for name, value in whole.items():
        assert torch.equal(value, skipped[name]), name


def test_a_global_hook_skips_nothing(skips):
    handle = nn.modules.module.register_module_forward_hook(lambda module, args, output: None)
    try:
        _grads("moe", torch.float32, scoped=True)
    finally:
        handle.remove()
    assert not skips


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
