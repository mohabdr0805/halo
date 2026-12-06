"""What each MoE change brings on two GPUs, at Lightning's shape: a MoE layer's forward and backward with its experts
split over the two ranks and a reentrant checkpoint, one change after the other in an order that alternates between
rounds, then relu2 alone on one rank's routed rows, with a mask on every block and on the last one only. Run from the
repository's root :
MASTER_PORT=29511 torchrun --nproc_per_node=2 competition/bench/moe_ablation.py 1024 8192 49152"""

import functools
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.checkpoint import checkpoint
from transformers.activations import ReLUSquaredActivation
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.relu2 import _BLOCK, _relu2_kernel, _relu2_tile
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.rank_log import log

ROUNDS = 3
STEPS = ("stock", "+ relu2 kernel", "+ unread expert output")

dist.init_process_group("nccl")
rank = dist.get_rank()
device = torch.device("cuda", rank)
torch.cuda.set_device(device)
apply_nemotron_h_patches()
config = {k: v for k, v in nemotron_h_lightning_config().items() if k not in ("architectures", "model_type")}
config = NemotronHConfig(**config)

torch.manual_seed(0)
stock = nn.Module()
stock.mixer = NemotronHMoE(config, layer_idx=1)
for param in stock.mixer.parameters():
    nn.init.normal_(param, std=0.02)
stock.to(device, torch.bfloat16)
gate = stock.mixer.gate
gate.e_score_correction_bias = torch.zeros_like(gate.e_score_correction_bias, dtype=torch.float32)
model = apply_ep_layers(stock, ParallelismConfig(ep_size=dist.get_world_size()).ep_config()).train()
moe = named_ep_layers(model)[0][1]
mlps = (moe, moe.shared_experts)
kernels, stock_relu2 = [mlp.act_fn for mlp in mlps], ReLUSquaredActivation()
recompute = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))


def apply(step: int) -> None:
    """The changes up to ``step`` on, the ones past it off."""
    for mlp, kernel in zip(mlps, kernels, strict=True):
        mlp.act_fn = kernel if step >= 1 else stock_relu2
    moe._DOWN_PROJ_IS_OUTPUT = step >= 2


def timed(run, warm: int = 6, passes: int = 15) -> float:
    for _ in range(warm):
        run()
    walls = []
    for _ in range(passes):
        torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - start) * 1e3)
    return statistics.median(walls)


def layer(tokens: int) -> None:
    generator = torch.Generator(device=device).manual_seed(100 + rank)
    hidden = torch.randn(1, tokens, config.hidden_size, device=device, generator=generator).bfloat16()
    hidden.requires_grad_(True)
    cotangent = torch.randn(hidden.shape, device=device, generator=generator).bfloat16() * 1e-3

    def run() -> None:
        model.zero_grad(set_to_none=True)
        hidden.grad = None
        bump_forward_generation()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            recompute(model.mixer, hidden).backward(cotangent)

    rounds = {step: [] for step in range(len(STEPS))}
    for index in range(ROUNDS):
        for step in sorted(rounds, reverse=index % 2 == 1):
            apply(step)
            rounds[step].append(timed(run))
    for step, times in rounds.items():
        spread = f"({min(times):.2f} to {max(times):.2f})"
        log(f"{tokens:6d} {STEPS[step]:24s} {statistics.median(times):7.2f} ms {spread}")


@triton.jit(do_not_specialize=["size"])
def _masked_relu2(x_ptr, grad_ptr, out_ptr, size, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    # relu2 with the mask on every block.
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    _relu2_tile(x_ptr, grad_ptr, out_ptr, offs, offs < size, BACKWARD)


def relu2_alone(tokens: int) -> None:
    """One forward and one backward launch on a rank's routed rows, top-k per token."""
    rows, width = config.num_experts_per_tok * tokens, config.moe_intermediate_size
    x = torch.randn(rows, width, device=device).bfloat16()
    grad = torch.randn(rows, width, device=device).bfloat16()
    kernels = (_masked_relu2, _relu2_kernel)
    outs = [torch.empty_like(x) for _ in kernels]
    grid = (triton.cdiv(x.numel(), _BLOCK),)

    def run(kernel, out) -> None:
        for backward in (False, True):
            kernel[grid](x, grad, out, x.numel(), BACKWARD=backward, BLOCK=_BLOCK)

    rounds = [[] for _ in kernels]
    for index in range(ROUNDS):
        for which in sorted(range(len(kernels)), reverse=index % 2 == 1):
            rounds[which].append(timed(functools.partial(run, kernels[which], outs[which])))
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    every, last = (statistics.median(times) for times in rounds)
    shape = f"{rows} rows of {width}"
    log(f"{tokens:6d} relu2 alone, {shape}: {every:.3f} ms masked on every block, {last:.3f} ms on the last")


for tokens in [int(argument) for argument in sys.argv[1:]] or [1024, 8192, 49152]:
    layer(tokens)
    relu2_alone(tokens)
dist.destroy_process_group()
