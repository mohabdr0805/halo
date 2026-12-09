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

I profiled a Mamba layer of Nemotron 3.5 Lightning (23 of its 52 layers), and the slowest part was the scan inside a chunk. Its einsums write a [chunk, chunk] decay and score tile of every head to memory and read it back. So I wrote Triton kernels in `halo/kernels/`, forward and backward, for that part (`ssd_intra.py`), for the state that goes from one chunk to the next (`ssd_inter.py`) and for the input and the output of the scan (`ssd_edges.py`). The decay sums are in fp64, because fp32 loses digits in their differences. The gated norm after the scan is one Triton pass each way now (`gated_group_norm.py`). In `halo/models/families/nemotron_h.py` I also put all the packed documents of a row in one scan, each one from a chunk boundary so no state goes to the next.

A reentrant checkpoint recomputes each block in the backward but never reads the output of that recompute, so the last projections of a block (`out_proj`, `o_proj`, `fc2_latent_proj` and the shared expert's `down_proj`) only run their backward there (`halo/models/unread_projection.py`).

In the MoE layers the same recompute runs the last expert GEMM and the unpermute again, but only the routing weight's gradient reads them. So I skip both there and take that gradient from the GEMM's input and the gradient that comes back to it (`halo/kernels/moe_permute.py`). The experts' relu2 is one Triton kernel each way too (`halo/kernels/relu2.py`).

Outside the layers, Liger cuts the loss of a 1,024-token row into 32 chunks, and each one reads and writes the head's whole gradient, so I give short rows fewer chunks (`halo/model_loading/liger/cross_entropy.py`). The reference row only trains on the completions, so the loss only takes the trained positions. And Halo's AdamWBF16 only used its grouped launch on B200 and B300, so I turned it on for Hopper (`halo/optimizers/adamw_bf16.py`).

The writeup gives what each change brings, and the layer benches are in `competition/bench/` with their output.

## Result

[filled from `compare.py report` after the full run of the row]

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

8 H200 on one node, measured on H200. [minutes, measured from an empty scratch root]

## What it builds on

The scan is the Mamba-2 SSD algorithm (https://arxiv.org/abs/2405.21060), that Transformers and Halo already run as einsums. `mamba_ssm/ops/triton` (https://github.com/state-spaces/mamba) already has Triton kernels for it with the same three steps and B and C per group, but Halo pins that path off and its image doesn't have it, so I wrote mine and I didn't reuse its code. The differences are that the decay sums are in fp64 where it uses fp32, no kernel uses atomics, and each document of a row starts at a chunk boundary with its own state. fla also has the same gated norm (https://github.com/fla-org/flash-linear-attention). The fewer chunks use a setting of Liger's fused loss (https://github.com/linkedin/Liger-Kernel), and the grouped optimizer launch is Halo's, I only turned it on for Hopper.

## Limits

- the kernels are tuned on H100 and H200 at Lightning's shape (chunk 128, head_dim 64, state 128), and I didn't measure them on B200 or B300
- the one product per group of heads only runs on Hopper, with the fp32 matmul precision at `highest` and several heads in a group, and anything else keeps the kernel that projects head by head
- the projection skip and the kernels of the scan's two ends start at 4,096 tokens in a micro-batch, so 1k and 2k at batch 1 don't gain from them
- a shape the kernels don't take runs Halo's einsum scan
- the MoE skip only runs for Nemotron-H, with expert parallelism and a reentrant checkpoint, and it moves the routing weight's gradient a little
- the two loss changes apply to every model with Halo's fused loss, they aren't neutral to the bit and they take a little more transient memory
- the `causal_conv1d` kernel doesn't give the same bits from one pass to the next, on the base too, so a whole training run isn't repeatable bit for bit
- the writeup gives the errors and the memory of each of these

## Acknowledgment

- Rules read and accepted by: @mohabdr0805, 2026-12-02
