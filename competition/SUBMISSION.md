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

I profiled a Mamba layer of Nemotron 3.5 Lightning (23 of its 52 layers), and the slowest block was the part of the scan inside a chunk, because it writes a [chunk, chunk] decay and score tile of every head to memory and reads it back. So I wrote Triton kernels in `halo/kernels/`, forward and backward, for that part (`ssd_intra.py`), for the state that goes from one chunk to the next (`ssd_inter.py`) and for the gated norm after the scan (`gated_group_norm.py`). The input and the output of the scan were fp32 copies and products of the whole row, so I wrote kernels for them too (`ssd_edges.py`). The products stay in fp32 without TF32 at Halo's default matmul precision, but the decay sums are in fp64 because fp32 loses digits in their differences. I wired them in `halo/models/families/nemotron_h.py`, where I also put all the packed documents of a row in one scan, and each one starts at a chunk boundary so no state goes to the next. A reentrant checkpoint recomputes each block but nothing reads its output, so I skip the last projections there (`halo/models/unread_projection.py`). With all of this, one Mamba layer at 8,192 tokens goes from 27.5 to 11.7 ms (57% less) on an H200, and its peak memory from 3.7 to 1.7 GiB, forward and backward, the base commit against mine. Outside the Mamba layer, the loss at 1,024 tokens goes from 30.8 to 5.0 ms because Liger cuts the row into 32 chunks that each rewrite the head's whole gradient, so I give short rows fewer chunks (`halo/model_loading/liger/cross_entropy.py`), and I turned on for Hopper the grouped launch that Halo's AdamWBF16 only used on B200 and B300 (`halo/optimizers/adamw_bf16.py`).

In the MoE layers, I noticed that the recompute of a reentrant checkpoint runs the last expert projection and the unpermute again, but only the router weight's gradient reads their output. So I skip both there and I take that gradient from the projection's input and its incoming gradient, because <hW, g> = <h, gW^T> (`halo/kernels/moe_permute.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`). I also wrote the relu2 of the experts and of the shared expert as one Triton kernel each way, bf16 in and out (`halo/kernels/relu2.py`), where the stock one runs the relu and the square as separate ops and, in the shared expert, squares in fp32 under autocast. And the expert rows are now written at the width DeepEP sends, so it doesn't copy them to pad them. Together they take a MoE layer at 8,192 tokens from 14.3 to 12.5 ms on two H200, and on top of the changes above, the whole step at 8192x1 from 11,206 to 11,925 tokens/s per GPU on 8 H200 (+6.4%).

## Result

[filled from `compare.py report` after the full run of the row]

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

8 H200 on one node, measured on H200. [minutes, measured from an empty scratch root]

## What it builds on

The scan is the Mamba-2 SSD algorithm (https://arxiv.org/abs/2405.21060), that Transformers and Halo already run as einsums. `mamba_ssm/ops/triton` (https://github.com/state-spaces/mamba) already has Triton kernels for it with the same three steps and B and C per group, and its backward also takes the gradients of the score tile and of the decay from one product with a running sum along the row, but Halo pins that path off and its image doesn't have it, so I wrote mine and I didn't reuse its code. The differences are that the decay sums are in fp64 where it uses fp32, no kernel uses atomics (it adds the decay's gradient with `atomic_add` in some of its kernels), and each document of a row starts at a chunk boundary with its own state. fla also has the same gated norm (https://github.com/fla-org/flash-linear-attention), and I measured mine against it on H100, the forwards are equal and mine is about 25% faster backward. The fewer chunks use a setting of Liger's fused loss (https://github.com/linkedin/Liger-Kernel), and the grouped optimizer launch is Halo's, I only turned it on for Hopper.

## Limits

I tuned the kernels on H100 and H200 at Lightning's shape (chunk 128, head_dim 64, state 128), and I didn't measure them on B200 or B300. The kernels still write one [chunk, chunk] score tile per group, because its heads share it. The skip of the blocks' last projections and the kernels of the scan's input and output start at 4,096 tokens in a micro-batch, so 1k and 2k at batch 1 don't gain from them, and a row that isn't a whole number of chunks keeps the eager input and output. The loss change applies to every model with Halo's fused causal LM loss, it isn't neutral to the bit because the head's bf16 gradient is rounded fewer times (its error to fp32 goes from 1.47e-3 to 1.41e-3 at 8,192 tokens), and it takes more transient memory up to 32,768 tokens. I measured the grouped optimizer launch on H200 only, it writes the same bits as one launch per parameter, and its gain shrinks as the rows get longer, I guess because the GPU then has enough work to hide the host. The reference row has no document boundaries, so the single scan doesn't show there, and a document shorter than a chunk still pays its padding to 128 tokens, like on the base. A shape the kernels don't take runs Halo's einsum scan, and so does the state passing with an initial state or a final state that needs a gradient. The kernels gave the same bits over 12 passes, but the `causal_conv1d` kernel doesn't, on the base too, so a whole training run isn't repeatable bit for bit. The MoE projection skip only runs for Nemotron-H, where the expert output is the projection times the routing weight and nothing else (in gpt-oss it takes a bias and in Muse Spark a norm, and I didn't check the other families), and only on the grouped expert path, with expert parallelism, a reentrant checkpoint and no adapter or low-precision path on that projection. It changes the router weight's gradient a little, its error to fp64 goes from 2.31e-3 to 2.86e-3 on the test, and a routing weight of exactly zero gets a zero gradient where the exact one isn't zero, but its router logit gets a zero gradient on the base too, because the sigmoid has no slope where it gives zero. I measured the MoE changes on H200 only, and the whole step at 8192x1 and 16384x3.

## Acknowledgment

- Rules read and accepted by: @mohabdr0805, 2026-12-02
