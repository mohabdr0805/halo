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

I profiled a Mamba layer of Nemotron 3.5 Lightning (23 of its 52 layers), and the slowest block was the part of the scan inside a chunk, because it writes a [chunk, chunk] decay and score tile of every head to memory and reads it back. So I wrote Triton kernels in `halo/kernels/`, forward and backward, for that part (`ssd_intra.py`), for the state that goes from one chunk to the next (`ssd_inter.py`) and for the gated norm after the scan (`gated_group_norm.py`), they stay in fp32 without TF32 but take the cumulative decay in fp64, and I wired them in `halo/models/families/nemotron_h.py`. I also put all the packed documents of a row in one scan, each one starts at a chunk boundary so no state goes to the next. At 1,024 tokens the loss was slow because Liger cuts the row into 32 chunks and each one reads and rewrites the head's whole gradient, so I give short rows fewer chunks (`halo/model_loading/liger/cross_entropy.py`). A reentrant checkpoint also recomputes each block but nothing reads its output, so I skip the last projections there (`halo/models/unread_projection.py`), and I reuse the scan output of the first pass when the GPU has the memory for it. On Hopper the optimizer also launched one kernel per parameter, because Halo only groups up to 256 parameters in a launch on B200 and B300, so I turned the grouped launch on for Hopper too (`halo/optimizers/adamw_bf16.py`) and it writes the same bits.

## Result

[filled from `compare.py report` after the full run of the row]

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

8 H200 on one node, measured on H200. [minutes, measured from an empty scratch root]

## What it builds on

Nothing. The chunked scan is the Mamba-2 SSD algorithm that upstream's code already implements, and the kernels are written for this submission.

## Limits

I tuned the kernels on H100 at Lightning's shape (chunk 128, head_dim 64, state 128), and I didn't measure them on B200 or B300. The recompute changes start at 4,096 tokens, so 1k and 2k at batch 1 don't gain from them. The scan outputs kept for the recompute take about 17 GiB at 49,152 tokens, so I stop keeping them past an eighth of the GPU memory, and by my calculation an 80 GB GPU would stop at about 28,000 tokens. The loss change applies to every model with Halo's fused loss, and it takes more transient memory up to 32,768 tokens. I measured the grouped optimizer launch on H200 only, and its gain shrinks as the rows get longer, I guess because the GPU then has enough work to hide the host. The reference row has no document boundaries, so the single scan doesn't show there, and many short documents scan more padding than before. A shape the kernels don't take runs upstream's einsums, and so does the state passing with an initial state or a final state that needs a gradient. The kernels gave the same bits over 12 passes, but Halo's causal convolution doesn't, on the base too, so a whole training run isn't repeatable bit for bit.

## Acknowledgment

- Rules read and accepted by: @mohabdr0805, 2026-12-02
