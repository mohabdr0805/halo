"""What each change brings on one GPU, at Lightning's shape: a Mamba layer's forward and backward under a reentrant
checkpoint, one change after the other in an order that alternates between rounds, then the fused loss with Liger's
chunks and with ours, its time and its peak memory, and with the prompts' labels ignored over every position and
over the trained ones. Run from the repository's root :
MASTER_PORT=29511 torchrun --nproc_per_node=1 competition/bench/layer_ablation.py 1024 8192 16384"""

import functools
import inspect
import json
import statistics
import sys
import time
import types

import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNormGated

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import _fused_causal_lm_loss, _loss_chunk_budget
from halo.models import unread_projection
from halo.models.families import nemotron_h
from tests.common.rank_log import log
from tests.gpu.kernels import test_nemotron_mamba_mixer as mixer

ROUNDS, NEVER = 3, 10**9
device = torch.device("cuda", 0)
torch.cuda.set_device(device)
with open("tests/common/nemotron_h_lightning_config.json") as file:
    mixer._config = config = json.load(file)
nemotron_h.apply_nemotron_h_patches()
KERNEL_FITS, EDGES_FIT = nemotron_h._intra_kernel_fits, nemotron_h._edge_kernels_fit
JOINT_FITS = nemotron_h._joint_scan_fits
KERNEL_NORM = NemotronHRMSNormGated.forward
MIN_TOKENS = unread_projection.MIN_TOKENS
STEPS = ("einsum scan", "+ scan kernels", "+ gated norm", "+ unread projection", "+ scan ends", "+ group projection")


def apply(step: int) -> None:
    """The changes up to ``step`` on, the ones past it off."""
    nemotron_h._intra_kernel_fits = KERNEL_FITS if step >= 1 else lambda *_: False
    NemotronHRMSNormGated.forward = KERNEL_NORM if step >= 2 else inspect.unwrap(KERNEL_NORM)
    unread_projection.MIN_TOKENS = MIN_TOKENS if step >= 3 else NEVER
    nemotron_h._edge_kernels_fit = EDGES_FIT if step >= 4 else lambda *_: False
    nemotron_h._joint_scan_fits = JOINT_FITS if step >= 5 else lambda *_: False


def timed(run, warm: int = 6, passes: int = 15) -> float:
    for _ in range(warm):
        run()
    walls = []
    for _ in range(passes):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - start) * 1e3)
    return statistics.median(walls)


def layer(tokens: int) -> None:
    block, hidden = mixer._block(device), mixer._hidden(tokens, device).requires_grad_(True)
    rounds = {step: [] for step in range(len(STEPS))}
    for index in range(ROUNDS):
        for step in sorted(rounds, reverse=index % 2 == 1):
            apply(step)
            rounds[step].append(timed(functools.partial(mixer._loss_and_grads, block, hidden, True)))
    for step, times in rounds.items():
        spread = f"({min(times):.2f} to {max(times):.2f})"
        log(f"{tokens:6d} {STEPS[step]:20s} {statistics.median(times):7.2f} ms {spread}")


def loss(tokens: int) -> None:
    vocab, width = config["vocab_size"], config["hidden_size"]
    weight = torch.randn(vocab, width, device=device).mul_(0.02).bfloat16().requires_grad_(True)
    hidden = torch.randn(tokens, width, device=device).bfloat16().requires_grad_(True)
    labels = torch.randint(0, vocab, (tokens,), device=device)

    def run(budget):
        kwargs = {"reduction": "sum", "chunk_mem_const": budget}
        liger_fused_linear_cross_entropy(hidden, weight, labels, None, **kwargs).backward()
        weight.grad = hidden.grad = None

    for budget in (1, _loss_chunk_budget(tokens)):
        wall = timed(functools.partial(run, budget))
        torch.cuda.reset_peak_memory_stats()
        inputs = torch.cuda.memory_allocated()
        run(budget)
        extra = (torch.cuda.max_memory_allocated() - inputs) / 2**20
        log(
            f"{tokens:6d} fused loss, chunk_mem_const {budget}: {wall:7.2f} ms, peak {extra:5.0f} MiB above its inputs"
        )
    # As on the reference row, which trains on the completions: UltraChat's prompts are 23 % of its tokens.
    prompts = labels.masked_fill(torch.arange(tokens, device=device) % 512 < 120, LABEL_IGNORE_INDEX)
    model = types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=weight))
    transform = types.SimpleNamespace(scale_hidden=lambda value: value, logit_scale=None)

    def every():
        run_on(
            liger_fused_linear_cross_entropy(hidden, weight, prompts, None, chunk_mem_const=_loss_chunk_budget(tokens))
        )

    def trained():
        run_on(_fused_causal_lm_loss(model, transform, hidden[None], None, prompts[None], {})[0])

    def run_on(value):
        value.backward()
        weight.grad = hidden.grad = None

    walls = [timed(every), timed(trained)]
    log(
        f"{tokens:6d} fused loss, prompts ignored: {walls[0]:7.2f} ms over every position, {walls[1]:7.2f} ms over the trained"
    )


for tokens in [int(argument) for argument in sys.argv[1:]] or [1024, 8192, 16384]:
    layer(tokens)
    loss(tokens)
