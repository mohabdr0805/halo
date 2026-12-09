"""Single-group EP expert divide deferred into AdamWBF16: weights, optimizer state, and logged grad norms match
the in-place divide bit for bit across multi-step training, while non-deferring optimizers keep the in-place pass."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism import grad_sync
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, local_grad_norm_sq
from halo.trainers.parallelism.grad_sync import GradientSyncMixin

MAX_NORM = 0.5
DIVISOR = 8


class _TinyEPModel(nn.Module):
    def __init__(self, dtype: torch.dtype, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.expert_up = nn.Parameter(torch.randn(4, 16, 8, generator=gen).to(dtype))
        self.expert_down = nn.Parameter(torch.randn(4, 8, 16, generator=gen).to(dtype))
        self.router = nn.Parameter(torch.randn(8, 16, generator=gen).to(dtype))
        self.dense = nn.Parameter(torch.randn(16, 16, generator=gen).to(dtype))


class _TinyEPTrainer(GradientSyncMixin, GradientClippingMixin):
    """Minimal single-group EP trainer combining the real sweep, global norm, and clip hand-off."""

    def __init__(self, model: _TinyEPModel, optimizer, *, stage_world_size: int = DIVISOR):
        self.model = model
        self.optimizer = optimizer
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self.state = SimpleNamespace(global_step=0)
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_chain_group = None
        self._ep_layers = lambda: [object()]
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            expert_replica_group=None,
            dispatch_ep_group=None,
            expert_tp_group=None,
            expert_tp_size=1,
            stage_world_size=stage_world_size,
            fp32_grad_reduce=False,
            is_deferred_dp=False,
        )
        self._install_ep_clip()

    def _top_level_model(self) -> nn.Module:
        return self.model

    def _get_sharded_expert_param_ids(self) -> set[int]:
        return {id(self.model.expert_up), id(self.model.expert_down)}

    def _get_ep_param_ids(self) -> set[int]:
        return {id(self.model.expert_up), id(self.model.expert_down), id(self.model.router)}

    def _tp_sharded_plain_param_ids(self) -> set[int]:
        return set()


def _named(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return list(model.named_parameters())


def _assign_step_grads(
    model: _TinyEPModel, dtype: torch.dtype, step: int, *, scale: float, empty_experts: bool
) -> None:
    gen = torch.Generator().manual_seed(100 + step)
    for name, param in model.named_parameters():
        if empty_experts and name.startswith("expert_"):
            param.grad = None
        else:
            param.grad = (torch.randn(param.shape, generator=gen) * scale).to(dtype)


def _run_steps(
    optimizer_cls,
    dtype: torch.dtype,
    *,
    max_norm: float,
    defer_divide: bool,
    monkeypatch,
    stage_world_size: int = DIVISOR,
) -> tuple[_TinyEPModel, torch.optim.Optimizer, list[torch.Tensor], list[bool]]:
    model = _TinyEPModel(dtype)
    optimizer = optimizer_cls(_named(model), lr=1e-2)
    trainer = _TinyEPTrainer(model, optimizer, stage_world_size=stage_world_size)
    if not defer_divide:
        monkeypatch.setattr(grad_sync, "_expert_divide_deferring_optimizer", lambda *_a, **_kw: None)

    norms: list[torch.Tensor] = []
    grads_untouched: list[bool] = []
    # Step 0: clipped (large grads), step 1: unclipped (tiny grads), step 2: empty expert route, step 3: clipped again.
    schedule = ((4.0, False), (0.01, False), (4.0, True), (3.0, False))
    for step, (grad_scale, empty_experts) in enumerate(schedule):
        trainer.state.global_step = step
        _assign_step_grads(model, dtype, step, scale=grad_scale, empty_experts=empty_experts)
        before = None if model.expert_up.grad is None else model.expert_up.grad.clone()
        norm = trainer.accelerator.clip_grad_norm_(model.parameters(), max_norm)
        norms.append(norm.detach().clone())
        if before is not None:
            grads_untouched.append(torch.equal(model.expert_up.grad, before))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return model, optimizer, norms, grads_untouched


def _assert_bit_identical(
    got: tuple[_TinyEPModel, torch.optim.Optimizer, list[torch.Tensor]],
    ref: tuple[_TinyEPModel, torch.optim.Optimizer, list[torch.Tensor]],
) -> None:
    got_model, got_opt, got_norms = got
    ref_model, ref_opt, ref_norms = ref
    for step, (g_norm, r_norm) in enumerate(zip(got_norms, ref_norms, strict=True)):
        assert torch.equal(g_norm, r_norm), f"step {step} logged grad norm diverged: {g_norm} vs {r_norm}"
    for (name, g_p), (_, r_p) in zip(got_model.named_parameters(), ref_model.named_parameters(), strict=True):
        assert torch.equal(g_p.detach(), r_p.detach()), f"param {name} diverged"
        g_state, r_state = got_opt.state[g_p], ref_opt.state[r_p]
        assert g_state.keys() == r_state.keys(), f"state keys for {name} diverged"
        for key in r_state:
            if isinstance(r_state[key], torch.Tensor):
                assert torch.equal(g_state[key], r_state[key]), f"optimizer state {name}.{key} diverged"
            else:
                assert g_state[key] == r_state[key], f"optimizer state {name}.{key} diverged"


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=("bf16", "fp32"))
@pytest.mark.parametrize("max_norm", (MAX_NORM, 0.0), ids=("clipped", "unclipped"))
def test_deferred_expert_divide_matches_in_place_bit_for_bit(dtype, max_norm, monkeypatch):
    got_model, got_opt, got_norms, untouched = _run_steps(
        AdamWBF16, dtype, max_norm=max_norm, defer_divide=True, monkeypatch=monkeypatch
    )
    ref_model, ref_opt, ref_norms, ref_untouched = _run_steps(
        AdamWBF16, dtype, max_norm=max_norm, defer_divide=False, monkeypatch=monkeypatch
    )

    assert all(untouched), "deferred path must leave expert grads untouched before optimizer.step()"
    assert not any(ref_untouched), "baseline path must divide expert grads in place"
    _assert_bit_identical((got_model, got_opt, got_norms), (ref_model, ref_opt, ref_norms))


@pytest.mark.parametrize("optimizer_cls", (torch.optim.AdamW, torch.optim.SGD), ids=("adamw", "sgd"))
def test_other_optimizers_keep_in_place_expert_divide(optimizer_cls):
    """Non-deferring optimizers divide expert grads in place during the sweep and match an explicit divide."""
    model = _TinyEPModel(torch.float32)
    ref_model = _TinyEPModel(torch.float32)
    optimizer = optimizer_cls(_named(model), lr=1e-2)
    ref_optimizer = optimizer_cls(_named(ref_model), lr=1e-2)
    trainer = _TinyEPTrainer(model, optimizer)

    for step, scale in enumerate((4.0, 0.01, 3.0)):
        trainer.state.global_step = step
        _assign_step_grads(model, torch.float32, step, scale=scale, empty_experts=False)
        _assign_step_grads(ref_model, torch.float32, step, scale=scale, empty_experts=False)
        before = model.expert_up.grad.clone()

        norm = trainer.accelerator.clip_grad_norm_(model.parameters(), MAX_NORM)
        assert not torch.equal(model.expert_up.grad, before), "non-deferring optimizer must divide in place"
        assert trainer._deferred_expert_divisor is None

        # Reference: divide experts by DIVISOR, compute bucketed global norm, clip, step.
        ref_model.expert_up.grad.div_(DIVISOR)
        ref_model.expert_down.grad.div_(DIVISOR)
        ref_norm = (
            local_grad_norm_sq([ref_model.router.grad, ref_model.dense.grad], device="cpu")
            + local_grad_norm_sq([ref_model.expert_up.grad, ref_model.expert_down.grad], device="cpu")
        ).sqrt()
        assert torch.equal(norm, ref_norm)
        coeff = torch.clamp(MAX_NORM / (ref_norm + 1e-6), max=1.0)
        for p in ref_model.parameters():
            p.grad.mul_(coeff)
        optimizer.step()
        ref_optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ref_optimizer.zero_grad(set_to_none=True)

    _assert_bit_identical((model, optimizer, []), (ref_model, ref_optimizer, []))


def test_non_power_of_two_divisor_stays_in_place():
    """Non-power-of-two divisors cannot scale bf16 grads and squared norms identically, so they keep div_."""
    model = _TinyEPModel(torch.bfloat16)
    optimizer = AdamWBF16(_named(model), lr=1e-2)
    trainer = _TinyEPTrainer(model, optimizer, stage_world_size=6)
    _assign_step_grads(model, torch.bfloat16, step=0, scale=4.0, empty_experts=False)
    before = model.expert_up.grad.clone()

    trainer.accelerator.clip_grad_norm_(model.parameters(), MAX_NORM)
    assert torch.equal(model.expert_up.grad, before.div(6))
    assert optimizer._deferred_grad_div is None
    assert trainer._deferred_expert_divisor is None


def test_zero_grad_clears_deferred_expert_divide():
    """A skipped step that calls zero_grad() before step() must not leak its expert divisor to the next step."""
    model = _TinyEPModel(torch.bfloat16)
    optimizer = AdamWBF16(_named(model), lr=1e-2)
    trainer = _TinyEPTrainer(model, optimizer)

    _assign_step_grads(model, torch.bfloat16, step=0, scale=4.0, empty_experts=False)
    trainer.accelerator.clip_grad_norm_(model.parameters(), MAX_NORM)
    assert optimizer._deferred_grad_div is not None
    optimizer.zero_grad(set_to_none=True)
    assert optimizer._deferred_grad_div is None
    assert optimizer._grad_scale is None


def test_fused_launch_splits_expert_and_non_expert_scales(monkeypatch):
    """On Hopper/Blackwell fused launches, divided experts get scale/divisor while non-experts keep scale."""

    class _FakeCudaParam(nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    model = _TinyEPModel(torch.bfloat16)
    for name in ("expert_up", "expert_down", "router", "dense"):
        setattr(model, name, _FakeCudaParam(getattr(model, name).detach().clone()))
    optimizer = AdamWBF16(_named(model), lr=1e-2)
    trainer = _TinyEPTrainer(model, optimizer)
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _device: 256)

    launches: list[tuple[list[int], torch.Tensor | None]] = []

    def _record_launch(updates, grad_scale, _skip):
        launches.append(([id(u.param) for u in updates], None if grad_scale is None else grad_scale.clone()))

    monkeypatch.setattr(adamw_bf16, "_fused_adam_bf16_step", _record_launch)

    expert_ids = {id(model.expert_up), id(model.expert_down)}
    non_expert_ids = {id(model.router), id(model.dense)}

    # Step 0: clipped -> experts get clip / 8, non-experts get clip.
    trainer.state.global_step = 0
    _assign_step_grads(model, torch.bfloat16, step=0, scale=4.0, empty_experts=False)
    trainer.accelerator.clip_grad_norm_(model.parameters(), MAX_NORM)
    clip_scale = optimizer._grad_scale.clone()
    optimizer.step()

    assert len(launches) == 2
    by_set = {frozenset(ids): scale for ids, scale in launches}
    assert torch.equal(by_set[frozenset(expert_ids)], clip_scale / DIVISOR)
    assert torch.equal(by_set[frozenset(non_expert_ids)], clip_scale)

    # Step 1: unclipped (max_norm=0) -> experts get 1/8, non-experts get None.
    launches.clear()
    trainer.state.global_step = 1
    _assign_step_grads(model, torch.bfloat16, step=1, scale=4.0, empty_experts=False)
    trainer.accelerator.clip_grad_norm_(model.parameters(), 0.0)
    optimizer.step()

    assert len(launches) == 2
    by_set = {frozenset(ids): scale for ids, scale in launches}
    assert torch.equal(by_set[frozenset(expert_ids)], torch.tensor(1.0 / DIVISOR, dtype=torch.float32))
    assert by_set[frozenset(non_expert_ids)] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
