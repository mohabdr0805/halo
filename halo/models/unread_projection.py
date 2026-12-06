"""The last projections of a layer under a reentrant checkpoint, skipped in its recompute: the value of the recompute's
output is never read, so only their backward is left to run."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterable, Iterator

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.modules import module as torch_module

from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope

# Below this many tokens a recompute gains nothing: the work saved is shorter than the Python around the skip.
MIN_TOKENS = 4096


@functools.cache
def _zero(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """One zero per device and dtype, kept so a skip launches nothing."""
    return torch.zeros((), device=device, dtype=dtype)


class _UnreadLinear(torch.autograd.Function):
    """``F.linear`` with no bias and no value: zeros forward, its gradients backward, bit for bit."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _zero(x.device, x.dtype).expand(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        flat = grad.reshape(-1, grad.shape[-1])
        dx = flat.mm(weight).view(x.shape) if ctx.needs_input_grad[0] else None
        dw = flat.t().mm(x.reshape(-1, x.shape[-1])) if ctx.needs_input_grad[1] else None
        return dx, dw


def _unread_linear(linear: nn.Linear, scope: RecomputeScope, x: torch.Tensor) -> torch.Tensor:
    weight = linear.weight
    if active_recompute_scope() is not scope:  # another thread or another pass calls it: a plain forward
        return F.linear(x, weight)
    autocast = torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type)
    # A projection autocast would cast, or a tensor subclass (DTensor), runs whole.
    casts = x.dtype != weight.dtype or (autocast and x.dtype != autocast)
    if casts or type(weight) is not nn.Parameter or x.shape[:-1].numel() < MIN_TOKENS:
        return F.linear(x, weight)
    return _UnreadLinear.apply(x, weight)


def _skippable(path: tuple[nn.Module | None, ...]) -> bool:
    """A forward hook reads the value, on the projection or on a module around it."""
    linear = path[-1]
    if type(linear) is not nn.Linear or linear.bias is not None or "forward" in vars(linear):
        return False
    return not torch_module._global_forward_hooks and not any(module._forward_hooks for module in path)


@contextlib.contextmanager
def unread_projections(layer: nn.Module, projections: Iterable[tuple[nn.Module | None, ...]]) -> Iterator[None]:
    """In ``layer``'s own reentrant recompute, ``projections`` compute no value. Each is the modules under ``layer``
    down to it, and has to feed ``layer``'s output and nothing else, through adds and views. A projection with a bias, an
    adapter, a forward of its own, or a forward hook on its path runs whole."""
    scope = active_recompute_scope()
    skipped = []
    if scope is not None and scope.is_reentrant_recompute and layer.gradient_checkpointing and layer.training:
        skipped = [path[-1] for path in projections if _skippable(path)]
    for linear in skipped:
        linear.forward = functools.partial(_unread_linear, linear, scope)
    try:
        yield
    finally:
        for linear in skipped:
            del linear.forward
