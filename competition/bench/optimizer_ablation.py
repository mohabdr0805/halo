"""What each optimizer change brings on one H200: one rank's gradient clip and AdamWBF16 step in the row's EP8 layout,
one change after the other in an order that alternates between rounds. A ~20 ms matmul is queued before each step, so
the host runs ahead of the GPU where it can, and the GPU time between two events is what counts. Run from the
repository's root :
python competition/bench/optimizer_ablation.py"""

import json
import statistics
import sys
import time
from pathlib import Path

import torch

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import bucketed_grad_norm_sq, clip_coefficient, local_grad_norm_sq


def say(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


ROUNDS = 10
WARM = 3
STEPS = ("base", "+ many tensors per launch", "+ 48 registers", "+ divide in the step", "+ grouped norm")
EP = 8

config = json.loads(Path("tests/common/nemotron_h_lightning_config.json").read_text())
hidden, layers = config["hidden_size"], 23  # Lightning's MoE layers
experts = config["n_routed_experts"] // EP
# One rank's gradients: its experts' two banks per MoE layer, the replicated router and shared expert, and its FSDP
# shards of the rest (sizes rounded from the row's layout).
shapes = {
    "expert": [(experts, hidden, config["moe_intermediate_size"])] * (2 * layers),
    "other": [(config["n_routed_experts"], hidden)] * layers
    + [(config["moe_shared_expert_intermediate_size"] * hidden,)] * (2 * layers),
    "fsdp": [(10_000,)] * 200 + [(3_410_000,)] * 63,
}
device = torch.device("cuda")
torch.manual_seed(0)
buckets = {name: [] for name in shapes}
named = []
for name, sizes in shapes.items():
    for i, size in enumerate(sizes):
        p = torch.nn.Parameter(torch.randn(size, device=device, dtype=torch.bfloat16) * 0.02)
        p.grad = torch.randn(size, device=device, dtype=torch.bfloat16) * 1e-3
        buckets[name].append(p)
        named.append((f"{name}.{i}", p))
expert_ids = {id(p) for p in buckets["expert"]}
expert_grads = [p.grad.clone() for p in buckets["expert"]]
optimizer = AdamWBF16(named, lr=1e-4)
counts = ", ".join(f"{len(v)} {k} ({sum(p.numel() for p in v) / 1e9:.2f}B)" for k, v in buckets.items())
say(f"{torch.cuda.get_device_name()}, gradients: {counts}")


def apply(step: int) -> None:
    """The changes up to ``step`` on, the ones past it off."""
    many = {(9, 0)} if step >= 1 else set()
    adamw_bf16._MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)} | many)
    adamw_bf16._ADAM_MAX_REGISTERS_BY_CAPABILITY = {(9, 0): 48} if step >= 2 else {}
    adamw_bf16._tensors_per_launch.cache_clear()
    adamw_bf16._adam_max_registers.cache_clear()


def clip_and_step(step: int) -> None:
    grads = {name: [p.grad for p in params] for name, params in buckets.items()}
    if step < 3:
        for g in grads["expert"]:
            g.div_(EP)
    else:
        optimizer.defer_grad_divide(expert_ids, EP)
    if step < 4:
        norms = {name: local_grad_norm_sq(g, device=device) for name, g in grads.items()}
    else:
        norms = bucketed_grad_norm_sq(grads, device=device)
    if step >= 3:
        norms["expert"] = norms["expert"] / (EP * EP)
    optimizer.defer_grad_scale(clip_coefficient(1.0, sum(norms.values()).sqrt()))
    optimizer.step()


queued = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16)
gpu = {step: [] for step in range(len(STEPS))}
host = {step: [] for step in range(len(STEPS))}
for index in range(WARM + ROUNDS):
    for step in sorted(gpu, reverse=index % 2 == 1):
        apply(step)
        for p, g in zip(buckets["expert"], expert_grads, strict=True):
            p.grad.copy_(g)
        torch.cuda.synchronize()
        for _ in range(12):
            queued @ queued
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        began = time.perf_counter()
        clip_and_step(step)
        enqueued = time.perf_counter()
        end.record()
        torch.cuda.synchronize()
        if index >= WARM:
            gpu[step].append(start.elapsed_time(end))
            host[step].append((enqueued - began) * 1e3)
for step, name in enumerate(STEPS):
    times = gpu[step]
    spread = f"({min(times):.2f} to {max(times):.2f})"
    say(f"{name:26s} {statistics.median(times):6.2f} ms {spread}, host enqueue {statistics.median(host[step]):.2f} ms")
