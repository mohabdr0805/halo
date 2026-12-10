# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal
- Team lead: @mohabdr0805
- Branch of the public fork that holds the final code: work

## What changed and why

I profiled a Mamba layer of Nemotron 3.5 Lightning (23 of its 52 layers), and the slowest part was the scan inside a chunk. Its einsums write a [chunk, chunk] decay and score tile of every head to memory and read it back. So I wrote Triton kernels in `halo/kernels/`, forward and backward, for that part (`ssd_intra.py`), for the state that goes from one chunk to the next (`ssd_inter.py`) and for the input and the output of the scan (`ssd_edges.py`). The decay sums are in fp64, because fp32 loses digits in their differences. The gated norm after the scan is one Triton kernel each way now, plus a small reduction for the weight's gradient (`gated_group_norm.py`). In `halo/models/families/nemotron_h.py` I also put all the packed documents of a row in one scan, each one from a chunk boundary so no state goes to the next.

A reentrant checkpoint recomputes each block in the backward but never reads the output of that recompute, so the last projections of a block (`out_proj`, `o_proj`, the shared expert's `down_proj`, and `fc2_latent_proj` in the models that have one, not Lightning) only run their backward there (`halo/models/unread_projection.py`).

In the MoE layers the same recompute runs the last expert GEMM and the unpermute again, but only the routing weight's gradient reads them. So I skip both there and take that gradient from the GEMM's input and the gradient that comes back to it (`halo/kernels/moe_permute.py`). The experts' relu2 is one Triton kernel each way too (`halo/kernels/relu2.py`). Only the picked experts' sigmoids read the router's logits, so from 8,192 tokens per rank its input gradient only reads those experts' rows of the weight (`halo/kernels/router_linear.py`). And DeepEP's wire pads the hidden size to a multiple of 256, so with the grouped GEMM the experts take the received rows at that width, and the permute and the unpermute read and write its zero tail instead of a copy at the real width (`halo/distributed/expert_parallel/deepep/backends.py`).

Outside the layers, Liger cuts the loss of a 1,024-token row into 32 chunks, and each one reads and writes the head's whole gradient, so I give short rows fewer chunks (`halo/model_loading/liger/cross_entropy.py`). The reference row only trains on the completions, so the loss only takes the trained positions. Halo's AdamWBF16 only used its grouped launch on B200 and B300, so I turned it on for Hopper, where its kernel also gets 48 registers because 32 spills there (`halo/optimizers/adamw_bf16.py`). The divide of the expert gradients by 8 goes into the clip scale the kernel already applies, and the clip's norm is one Triton kernel over the gradients of a rank, by dtype and alignment, with a second one for the sum (`halo/kernels/grad_norm.py`).

The benches of the two layers and of the optimizer step are in `competition/bench/` with their output.

## Result

The full row on 8 H200 was preempted on Modal after 5 of its 12 points. Modal restarted it on another node, where the kit didn't read the finished launches back, so a run from the start would have ended after the deadline. That's why there is no result block. The 5 points that finished, all in one container, from the kit's recordings (`competition/bench/row_partial.txt`):

| point | base tokens/s/GPU | head tokens/s/GPU | head / base |
|---|---|---|---|
| seq 1k, batch 1 | 2,372 | 3,046 | 1.28 |
| seq 1k, batch 32 | 8,145 | 14,533 | 1.78 |
| seq 2k, batch 1 | 4,642 | 6,004 | 1.29 |
| seq 2k, batch 20 | 8,211 | 14,581 | 1.78 |
| seq 4k, batch 1 | 6,370 | 10,254 | 1.61 |

The losses match the base's on every point, and at the largest batches the head reserves less memory (73.9 against 84.8 GiB at batch 32, 93.0 against 104.5 at batch 20). Two more points of the row were measured against the base in the 8-GPU A/B of the trees, on another node the same morning (`competition/bench/ab8_summary.txt`): 7,203 to 12,133 tokens/s/GPU at seq 8k, batch 1 (1.68), and 7,612 to 13,219 at seq 16k, batch 3 (1.74, without the optimizer changes). The 4 points left (4k batch 11, 8k batch 6, 16k batch 1, 32k batch 1) aren't measured against the base.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

8 H200 on one node, measured on H200. About 2 minutes with the model and data already on disk and warm kernel caches. I didn't time it from an empty scratch root and HF cache.

## What it builds on

The scan is the Mamba-2 SSD algorithm (https://arxiv.org/abs/2405.21060), that Transformers and Halo already run as einsums. `mamba_ssm/ops/triton` (https://github.com/state-spaces/mamba) already has Triton kernels for it with the same three steps and B and C per group, but Halo pins that path off and its image doesn't have it, so I wrote mine and I didn't reuse its code. The differences are that the decay sums are in fp64 where it uses fp32, no kernel uses atomics, and each document of a row starts at a chunk boundary with its own state. fla also has the same gated norm (https://github.com/fla-org/flash-linear-attention). The fewer chunks use a setting of Liger's fused loss (https://github.com/linkedin/Liger-Kernel), and the grouped optimizer launch is Halo's, I turned it on for Hopper.

## Limits

- the kernels are tuned on H100 and H200 at Lightning's shape (chunk 128, head_dim 64, state 128), and I didn't measure them on B200 or B300
- the one product per group of heads only runs on Hopper, with the fp32 matmul precision at `highest` and several heads in a group, and anything else keeps the kernel that projects head by head
- the projection skip and the kernels of the scan's two ends start at 4,096 tokens in a micro-batch, so 1k and 2k at batch 1 don't gain from them
- a shape the kernels don't take runs Halo's einsum scan
- the MoE skip only runs for Nemotron-H, with expert parallelism and a reentrant checkpoint, and it moves the routing weight's gradient a little
- the two loss changes apply to the models that go through Halo's fused loss forward (`build_lce_forward`), they aren't neutral to the bit and they take a little more transient memory
- the default `causal_conv1d` backward doesn't give the same bits from one pass to the next, on the base too, so a whole training run isn't repeatable bit for bit without `CAUSAL_CONV1D_DETERMINISTIC=1`
- the 48 registers are only for Hopper, the divide in the step only runs with one EP group, a power-of-two divisor and AdamWBF16, and the grouped norm sums in another order, so it isn't neutral to the bit
- the writeup gives the errors and the memory of each of these

## Acknowledgment

- Rules read and accepted by: @mohabdr0805, 2026-12-02
