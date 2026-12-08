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

I profiled a Mamba layer of Nemotron 3.5 Lightning (23 of its 52 layers), and the slowest part was the scan inside a chunk. Its einsums write a [chunk, chunk] decay and score tile of every head to memory and read it back. So I wrote Triton kernels in `halo/kernels/`, forward and backward, for that part (`ssd_intra.py`) and for the state that goes from one chunk to the next (`ssd_inter.py`). The decay sums are in fp64, because fp32 loses digits in their differences. The heads of a group share B and C, so the state that enters a chunk is projected for all the heads of a group in one cuBLAS product, and the chunk's kernel adds it as it writes the output. The input and the output of the scan were fp32 copies and products of the whole row, so their kernels read the conv's bf16 output in place (`ssd_edges.py`), and the read-out adds the output's `D * hidden` as it writes it. The gated norm after the scan ran eight elementwise ops and a reduction, and ran them again in the recompute, so it is one Triton pass each way now (`gated_group_norm.py`). With all of this a Mamba layer at 8,192 tokens goes from 27.4 to 10.7 ms on an H200, and its peak memory from 3.7 to 1.6 GiB. In `halo/models/families/nemotron_h.py` I also put all the packed documents of a row in one scan, each one from a chunk boundary so no state goes to the next.

A reentrant checkpoint recomputes each block in the backward but never reads the output of that recompute, so the last projections of a block (`out_proj`, `o_proj`, `fc2_latent_proj` and the shared expert's `down_proj`) only run their backward there (`halo/models/unread_projection.py`).

In the MoE layers the same recompute runs the last expert GEMM and the unpermute again, but only the routing weight's gradient reads them. So I skip both there and take that gradient from the GEMM's input and the gradient that comes back to it, divided by the weight, because <hW, g> = <h, gW^T> and the gradient that comes back to h is (wg)W^T (`halo/kernels/moe_permute.py`). The experts' relu2 ran the relu and the square as separate ops, so it is one Triton kernel each way too, and only its last block masks its loads and stores, because with a mask on every block its forward and backward take 0.48 ms against 0.24 on a rank's 49,152 routed rows at 8,192 tokens (`halo/kernels/relu2.py`). A MoE layer at 8,192 tokens goes from 15.2 to 12.4 ms on two H200 with both.

Outside the layers, Liger cuts the loss of a 1,024-token row into 32 chunks, and each one reads and writes the head's whole gradient. So I give short rows fewer chunks (`halo/model_loading/liger/cross_entropy.py`), and the loss at 1,024 tokens goes from 30.8 to 5.1 ms. The reference row only trains on the completions, and Liger still projects the prompts' positions on the vocabulary, forward and backward, about 23% of the row on UltraChat. So the loss only takes the trained positions, and with those labels ignored it goes from 28.1 to 23.4 ms at 8,192 tokens (-17%) and from 172.5 to 136.7 ms at 49,152 (-21%). And Halo's AdamWBF16 only used its grouped launch on B200 and B300, so I turned it on for Hopper (`halo/optimizers/adamw_bf16.py`).

## Result

[filled from `compare.py report` after the full run of the row]

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

8 H200 on one node, measured on H200. [minutes, measured from an empty scratch root]

## What it builds on

The scan is the Mamba-2 SSD algorithm (https://arxiv.org/abs/2405.21060), that Transformers and Halo already run as einsums. `mamba_ssm/ops/triton` (https://github.com/state-spaces/mamba) already has Triton kernels for it with the same three steps and B and C per group, and its backward also takes the gradients of the score tile and of the decay from one product with a running sum along the row, but Halo pins that path off and its image doesn't have it, so I wrote mine and I didn't reuse its code. The differences are that the decay sums are in fp64 where it uses fp32, no kernel uses atomics (it adds the decay's gradient with `atomic_add` in some of its kernels), and each document of a row starts at a chunk boundary with its own state. fla also has the same gated norm (https://github.com/fla-org/flash-linear-attention). The fewer chunks use a setting of Liger's fused loss (https://github.com/linkedin/Liger-Kernel), the trained positions are selected before it, and the grouped optimizer launch is Halo's, I only turned it on for Hopper.

## Limits

- the kernels are tuned on H100 and H200 at Lightning's shape (chunk 128, head_dim 64, state 128), and I didn't measure them on B200 or B300
- the one product per group of heads only runs on Hopper, with the fp32 matmul precision at `highest` and several heads in a group, and anything else keeps the kernel that projects head by head. The mixer's GPU tests run it at Lightning's shape (64 heads in 8 groups) and at Super VL's (128 in 8). It writes the projected state to memory, and the warm-up compiles 7 more kernel variants for it (27 against 20)
- the projection skip and the kernels of the scan's two ends start at 4,096 tokens in a micro-batch, so 1k and 2k at batch 1 don't gain from them, and the two ends also need a row of whole chunks
- a shape the kernels don't take runs Halo's einsum scan, and with an initial state or a final state that needs a gradient the passing between chunks goes back to its einsums
- the score tile C B^T of each chunk is still written to memory, once per group of heads, by a cuBLAS product
- the reference row has no document boundaries, so the single scan doesn't show there
- the MoE skip only runs for Nemotron-H, the only family I tested it on. In gpt-oss the expert output takes a bias and in Muse Spark a norm, so they can't take it as it is. It also needs expert parallelism and a reentrant checkpoint, and it doesn't run with the low-precision experts or an adapter on `down_proj`
- it moves the routing weight's gradient a little, its error to fp64 goes from 2.31e-3 to 2.86e-3 on the test, and the router logits' from 2.35e-3 to 3.01e-3 through Lightning's routing on 8 experts (top 6 of a biased sigmoid, renormalized, times 2.5). A weight of exactly zero gets a zero gradient, which leaves its router logit's gradient at zero like on the base
- the two loss changes apply to every model with Halo's fused loss and they aren't neutral to the bit, the head gradient's error to fp32 goes from 1.47e-3 to 1.41e-3 at 8,192 tokens with the fewer chunks, and from 3.31e-3 to 3.24e-3 on the test with the trained positions (8,192 tokens, 23% of the labels ignored)
- the fewer chunks take more transient memory up to 32,768 tokens, 448 MiB more at most on Lightning's head (at 8,192 tokens), and the trained positions 135 MiB more at 49,152 tokens with 23% of the labels ignored, and more with fewer ignored, because they copy the hidden states they keep (up to 252 MiB there, nothing when no label is ignored). At 1,024 tokens the trained positions make the loss 0.2 to 0.4 ms slower
- I measured the grouped optimizer launch, the MoE changes, the one product per group of heads and the trained positions on H200 only, and the launch writes the same bits as one launch per parameter
- the `causal_conv1d` kernel doesn't give the same bits from one pass to the next, on the base too, so a whole training run isn't repeatable bit for bit

## Acknowledgment

- Rules read and accepted by: @mohabdr0805, 2026-12-02
