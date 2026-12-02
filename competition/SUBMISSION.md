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

Nemotron 3.5 Lightning has 23 Mamba layers out of 52, and in Halo their chunked scan runs as a chain of fp32 einsums, which writes a [chunk, chunk] decay and score tile of every head to memory and reads it back. I replaced it with Triton kernels, forward and backward, in `halo/kernels/`. `ssd_intra.py` does the part inside a chunk, with the decay and the causal mask computed in registers, and `ssd_inter.py` passes the state from one chunk to the next in one pass over the chunks, where upstream builds a [chunks, chunks] product per head. `gated_group_norm.py` does the mixer's gated RMS norm in one pass over memory, where the eager form runs eight elementwise ops and a reduction, and runs them again under recompute. The packed documents of a row now go through one scan, each document starts at a chunk boundary and is padded with its own last token, so no state crosses from one document to the next and the pads get a zero gradient. Every product and sum stays in fp32 without TF32, and the cumulative decay is taken in fp64, so only the summation order changes, and each program writes its own outputs without atomics, so a run is repeatable. The patch is wired in `halo/models/families/nemotron_h.py`, and it keeps upstream's einsums for the shapes the kernels don't take.

## Result

[filled from `compare.py report` after the full run of the row]

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

8 H100 on one node, measured on H100. [minutes, measured from an empty scratch root]

## What it builds on

Nothing. The chunked scan is the Mamba-2 SSD algorithm that upstream's code already implements, and the kernels are written for this submission.

## Limits

The kernels were tuned on H100 at Lightning's shape (chunk 128, head_dim 64, state 128), and they were not measured on B200 or B300. They only change the Mamba layers, the MoE and attention layers run as before. Each document is padded to the next chunk boundary, so a batch of many short documents scans more padded tokens than before.

## Acknowledgment

- Rules read and accepted by: @mohabdr0805, 2026-12-02
