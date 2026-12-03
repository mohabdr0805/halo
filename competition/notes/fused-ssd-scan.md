# Fused SSD scan for Nemotron-H

> I wrote this note on the base commit, before the kernels, and I kept it as it was. What I built is in `competition/SUBMISSION.md`, and two things changed on the way : the cumulative decay is in fp64, because fp32 loses digits in the differences, and the work didn't stop at the scan (the recompute, the loss and the optimizer). The timings are from `competition/bench/layer_ablation.py`, the output is beside it.

A Triton kernel for the Mamba-2 chunked scan of Nemotron 3.5 Lightning, forward and backward, in place of the einsum chain in `_grouped_chunk_scan` (`halo/models/families/nemotron_h.py`). Track opt-nemotron, category sft-step-time, row `nemotron-3.5-lightning-sft-ep8`.

## Why

`agent-docs/models/nemotron-h.md` measures Lightning at ep8 and 8,192 tokens (8x B300) : the Mamba layers take 58.0% of forward and backward, MoE 36.2%. The scan runs in fp32 as PyTorch einsums, no native scan kernel ships, and the fused `mamba-ssm` path is pinned off on purpose (`_no_fused_scan`), so the scan has no fused path today.

The intra-chunk part is the heavy one. `L = exp(segment_sum(A))` and `M = G * L` are written to memory as `[batch, chunks, 128, 128, heads]` fp32 tensors, then read again by the einsum with `x`. At Lightning's shape (chunk 128, 64 heads, head_dim 64, 8 groups, state 128) and 8,192 tokens, each of them is 67M values, so 268 MB, for a product that only needs one 128x128 tile per chunk and head.

## Plan

- intra-chunk forward : one program per (chunk, head), `C B^T` for the head's group, the decay `exp(a_l - a_s)` and the causal mask computed in registers, multiplied with `x` without writing `L` or `M`
- backward for the same block, gradients to `x`, `B`, `C` and the cumulative `A`
- the state passing between chunks after that, if the profile says it's worth it
- fp32 math everywhere, so only the summation order changes. No TF32 and no bf16 cast, because both change the numbers

## Verification

- forward output and every gradient against the current `_grouped_chunk_scan`, on one layer at Lightning's shape, with packed documents (`seq_idx`) and padded rows
- then `compare.py run nemotron-3.5-lightning-sft-ep8` against the base commit, all 12 points, 3 repeats each side

First step : time each block of the current scan at Lightning's shape, to see how much of it the intra-chunk part takes before writing the kernel.
