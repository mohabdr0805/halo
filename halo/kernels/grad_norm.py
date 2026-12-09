"""Grouped Triton sum-of-squares kernel over many gradient tensors in up to three reduction buckets, replacing
PyTorch's 200+ ``torch._foreach_norm`` ``multi_tensor_apply`` launches with two deterministic, atomic-free launches."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

NUM_BUCKETS = 3
# 4096 elems/block * 16 blocks/tile = 65536 elems/tile (128 KiB bf16), matching MultiTensorApply's chunk size while
# letting 1024 persistent CTAs saturate H200/B200/B300 HBM bandwidth in a single launch.
_BLOCK_SIZE = 4096
_BLOCKS_PER_TILE = 16
_TILE_ELEMS = _BLOCK_SIZE * _BLOCKS_PER_TILE
_MAX_CTAS = 1024
# Power-of-two table capacity: covers all 378 Nemotron-3.5-Lightning EP8 gradients in one launch (9 halvings).
_MAX_TENSORS_PER_LAUNCH = 512
_NUM_WARPS = 8
_VEC_BYTES = tl.constexpr(16)

# Rows of the int64 index table: cumulative first tile (row 0), element count, signed element offset, bucket slot.
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFFSET = tl.constexpr(2)
_ROW_BUCKET = tl.constexpr(3)

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float32})


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors", "total_tiles", "num_ctas"])
def _grouped_norm_sq_kernel(
    base_ptr,
    index_table,
    partials_ptr,
    num_tensors,
    total_tiles,
    num_ctas,
    ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_TILE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Persistent grid-stride sum of squared elements across up to ``TABLE_SIZE`` tensors tagged into 3 buckets.
    Writes deterministic ``[num_ctas, 3]`` fp32 partials with no atomics; full aligned blocks use 128-bit loads."""
    VEC: tl.constexpr = _VEC_BYTES // base_ptr.dtype.element_ty.itemsize
    cta = tl.program_id(0)
    acc0 = tl.zeros((), dtype=tl.float32)
    acc1 = tl.zeros((), dtype=tl.float32)
    acc2 = tl.zeros((), dtype=tl.float32)

    for tile in range(cta, total_tiles, num_ctas):
        tensor = 0
        for level in tl.static_range(_halvings(TABLE_SIZE)):
            probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
            tensor = tl.where(tl.load(index_table + probe) <= tile, probe, tensor)
        first_tile = tl.load(index_table + tensor)
        n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
        off = tl.load(index_table + _ROW_OFFSET * num_tensors + tensor)
        bucket = tl.load(index_table + _ROW_BUCKET * num_tensors + tensor)
        if ALIGNED:
            off = tl.multiple_of(off, VEC)

        first_block = (tile - first_tile) * BLOCKS_PER_TILE
        end_block = tl.minimum(first_block + BLOCKS_PER_TILE, tl.cdiv(n_elements, BLOCK_SIZE))
        tile_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for block in range(first_block, end_block):
            base_off = block * BLOCK_SIZE
            offsets = base_off + tl.arange(0, BLOCK_SIZE).to(tl.int64)
            if base_off + BLOCK_SIZE <= n_elements:
                vals = tl.load(base_ptr + off + offsets).to(tl.float32)
            else:
                vals = tl.load(base_ptr + off + offsets, mask=offsets < n_elements, other=0.0).to(tl.float32)
            tile_acc += vals * vals

        tile_sum = tl.sum(tile_acc, axis=0)
        acc0 = tl.where(bucket == 0, acc0 + tile_sum, acc0)
        acc1 = tl.where(bucket == 1, acc1 + tile_sum, acc1)
        acc2 = tl.where(bucket == 2, acc2 + tile_sum, acc2)

    out_base = cta * 3
    tl.store(partials_ptr + out_base + 0, acc0)
    tl.store(partials_ptr + out_base + 1, acc1)
    tl.store(partials_ptr + out_base + 2, acc2)


@triton.jit(do_not_specialize=["num_ctas"])
def _reduce_partials_kernel(partials_ptr, out_ptr, num_ctas, BLOCK_R: tl.constexpr):
    """Sum ``[num_ctas, 3]`` fp32 partials deterministically into ``[3]``."""
    bucket = tl.program_id(0)
    idx = tl.arange(0, BLOCK_R)
    vals = tl.load(partials_ptr + idx * 3 + bucket, mask=idx < num_ctas, other=0.0)
    tl.store(out_ptr + bucket, tl.sum(vals, axis=0))


def _build_index_table(entries: Sequence[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, int]:
    """Pack ``(tensor, bucket_slot)`` into the 4-row int64 index table and return ``(table, total_tiles)``."""
    base = entries[0][0]
    base_ptr = base.data_ptr()
    itemsize = base.element_size()
    first_tiles: list[int] = []
    numels: list[int] = []
    offsets: list[int] = []
    buckets: list[int] = []
    total_tiles = 0
    for tensor, bucket in entries:
        n = tensor.numel()
        byte_offset = tensor.data_ptr() - base_ptr
        first_tiles.append(total_tiles)
        numels.append(n)
        offsets.append(byte_offset // itemsize)
        buckets.append(bucket)
        total_tiles += (n + _TILE_ELEMS - 1) // _TILE_ELEMS
    return torch.tensor([first_tiles, numels, offsets, buckets], dtype=torch.int64), total_tiles


def _launch_batch(entries: Sequence[tuple[torch.Tensor, int]], *, aligned: bool) -> torch.Tensor:
    """Run the two-stage grouped sum-of-squares on one same-dtype, same-alignment batch -> ``[3]`` fp32 tensor."""
    base = entries[0][0]
    device = base.device
    index, total_tiles = _build_index_table(entries)
    # A pageable copy stalls the stream; skipped on CPU under TRITON_INTERPRET=1.
    if device.type == "cuda":
        index = index.pin_memory().to(device, non_blocking=True)
    num_ctas = min(total_tiles, _MAX_CTAS)
    partials = torch.empty((num_ctas, NUM_BUCKETS), device=device, dtype=torch.float32)
    out = torch.empty(NUM_BUCKETS, device=device, dtype=torch.float32)
    _grouped_norm_sq_kernel[(num_ctas,)](
        base,
        index,
        partials,
        len(entries),
        total_tiles,
        num_ctas,
        ALIGNED=aligned,
        TABLE_SIZE=_MAX_TENSORS_PER_LAUNCH,
        BLOCKS_PER_TILE=_BLOCKS_PER_TILE,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )
    _reduce_partials_kernel[(NUM_BUCKETS,)](partials, out, num_ctas, BLOCK_R=_MAX_CTAS)
    return out


def can_use_grouped_norm(tensor: torch.Tensor) -> bool:
    """Contiguous bf16/fp32 CUDA tensors with element-aligned addresses enter the grouped Triton pass."""
    return (
        tensor.is_cuda
        and tensor.dtype in _SUPPORTED_DTYPES
        and tensor.is_contiguous()
        and tensor.data_ptr() % tensor.element_size() == 0
    )


def grouped_bucket_norm_sq(
    buckets: Sequence[Sequence[torch.Tensor]],
    *,
    device: torch.device | str,
) -> list[torch.Tensor]:
    """Sum of squared L2 norms for up to 3 buckets in one grouped Triton pass per ``(device, dtype, aligned)`` group.

    Every non-empty tensor must satisfy :func:`can_use_grouped_norm`; callers route excluded tensors through
    ``torch._foreach_norm``.
    """
    if len(buckets) > NUM_BUCKETS:
        raise ValueError(f"grouped_bucket_norm_sq accepts at most {NUM_BUCKETS} buckets, got {len(buckets)}")

    # Group by (device, dtype, 16-byte aligned) so aligned tensors always take 128-bit loads even beside an odd view.
    groups: dict[tuple[torch.device, torch.dtype, bool], list[tuple[torch.Tensor, int]]] = {}
    for slot, shards in enumerate(buckets):
        for tensor in shards:
            if tensor.numel() == 0:
                continue
            if not can_use_grouped_norm(tensor):
                raise ValueError(
                    f"grouped_bucket_norm_sq received unsupported tensor: device={tensor.device}, "
                    f"dtype={tensor.dtype}, contiguous={tensor.is_contiguous()}"
                )
            aligned = tensor.data_ptr() % _VEC_BYTES.value == 0
            groups.setdefault((tensor.device, tensor.dtype, aligned), []).append((tensor, slot))

    totals: torch.Tensor | None = None
    for (_dev, _dtype, aligned), entries in groups.items():
        for start in range(0, len(entries), _MAX_TENSORS_PER_LAUNCH):
            batch_totals = _launch_batch(entries[start : start + _MAX_TENSORS_PER_LAUNCH], aligned=aligned).to(device)
            totals = batch_totals if totals is None else totals + batch_totals

    if totals is None:
        return [torch.zeros((), device=device, dtype=torch.float32) for _ in buckets]
    # Distinct 0-dim storages: callers pass each bucket into in-place dist.all_reduce.
    return [totals[slot].clone() for slot in range(len(buckets))]
