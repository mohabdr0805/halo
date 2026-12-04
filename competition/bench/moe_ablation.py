"""What each MoE change brings on two GPUs, at Lightning's shape: a MoE layer's forward and backward with its experts
split over the two ranks and a reentrant checkpoint, one change after the other in an order that alternates between
rounds. Run from the repository's root :
MASTER_PORT=29511 torchrun --nproc_per_node=2 competition/bench/moe_ablation.py 1024 8192 49152"""

import functools
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.activations import ReLUSquaredActivation
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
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


for tokens in [int(argument) for argument in sys.argv[1:]] or [1024, 8192, 49152]:
    layer(tokens)
dist.destroy_process_group()
