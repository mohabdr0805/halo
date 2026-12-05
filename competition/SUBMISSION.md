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

I profiled a Mamba layer of Nemotron 3.5 Lightning (23 of its 52 layers), and the slowest block was the scan inside a chunk, because the einsums write a [chunk, chunk] decay and score tile of every head to memory and read it back. So I wrote Triton kernels for it in `halo/kernels/`, forward and backward, and for the state passing, the gated norm and the two ends of the scan, with the decay sums in fp64 because fp32 loses digits in their differences. In `halo/models/families/nemotron_h.py` I also put all the packed documents of a row in one scan, and the recompute of a reentrant checkpoint now skips what nothing reads, the last projections of each block (`halo/models/unread_projection.py`) and in the MoE layers the last expert GEMM and the unpermute, where the routing weight's gradient comes from <hW, g> = <h, gW^T> (`halo/kernels/moe_permute.py`). With all of this a Mamba layer at 8,192 tokens goes from 27.6 to 11.5 ms on an H200 and its peak memory from 3.7 to 1.7 GiB, and a MoE layer, with the experts' relu2 in one Triton kernel too, from 15.2 to 12.9 ms on two H200. Outside the layers, I give short rows fewer chunks in Liger's loss, which takes it from 30.8 to 5.1 ms at 1,024 tokens (`halo/model_loading/liger/cross_entropy.py`), and I turned on for Hopper the grouped launch of Halo's AdamWBF16 (`halo/optimizers/adamw_bf16.py`).

## Result

[filled from `compare.py report` after the full run of the row]

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

8 H200 on one node, measured on H200. [minutes, measured from an empty scratch root]

## What it builds on

The scan is the Mamba-2 SSD algorithm (https://arxiv.org/abs/2405.21060), that Transformers and Halo already run as einsums. `mamba_ssm/ops/triton` (https://github.com/state-spaces/mamba) already has Triton kernels for it with the same three steps and B and C per group, and its backward also takes the gradients of the score tile and of the decay from one product with a running sum along the row, but Halo pins that path off and its image doesn't have it, so I wrote mine and I didn't reuse its code. The differences are that the decay sums are in fp64 where it uses fp32, no kernel uses atomics (it adds the decay's gradient with `atomic_add` in some of its kernels), and each document of a row starts at a chunk boundary with its own state. fla also has the same gated norm (https://github.com/fla-org/flash-linear-attention). The fewer chunks use a setting of Liger's fused loss (https://github.com/linkedin/Liger-Kernel), and the grouped optimizer launch is Halo's, I only turned it on for Hopper.

## Limits

- the kernels are tuned on H100 and H200 at Lightning's shape (chunk 128, head_dim 64, state 128), and I didn't measure them on B200 or B300
- the projection skip and the kernels of the scan's two ends start at 4,096 tokens in a micro-batch, so 1k and 2k at batch 1 don't gain from them, and the two ends also need a row of whole chunks
- a shape the kernels don't take runs Halo's einsum scan, and with an initial state or a final state that needs a gradient the passing between chunks goes back to its einsums
- the score tile C B^T of each chunk is still written to memory, once per group of heads, by a cuBLAS product
- the reference row has no document boundaries, so the single scan doesn't show there
- the MoE skip only runs for Nemotron-H (in gpt-oss the expert output takes a bias and in Muse Spark a norm), with expert parallelism and a reentrant checkpoint, and not with the low-precision experts or an adapter on `down_proj`
- it moves the routing weight's gradient a little, its error to fp64 goes from 2.31e-3 to 2.86e-3 on the test, and a weight of exactly zero gets a zero gradient, which leaves its router logit's gradient at zero like on the base
- the loss change applies to every model with Halo's fused loss, it isn't neutral to the bit (the head gradient's error to fp32 goes from 1.47e-3 to 1.41e-3 at 8,192 tokens) and it takes more transient memory up to 32,768 tokens
- I measured the grouped optimizer launch and the MoE changes on H200 only, and the launch writes the same bits as one launch per parameter
- the `causal_conv1d` kernel doesn't give the same bits from one pass to the next, on the base too, so a whole training run isn't repeatable bit for bit

## Acknowledgment

- Rules read and accepted by: @mohabdr0805, 2026-12-02
