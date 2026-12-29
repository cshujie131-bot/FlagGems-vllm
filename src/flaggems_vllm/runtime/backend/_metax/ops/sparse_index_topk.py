# SPDX-License-Identifier: Apache-2.0
"""Length-bounded, score-stable selection with a short logical-index reorder."""

import torch
import triton
import triton.language as tl


@triton.jit
def _order_selected_indices(
    input, lengths, output, TOPK: tl.constexpr, limit: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    ids = tl.load(input + row * TOPK + column, column < TOPK, other=2147483647)
    length = tl.load(lengths + row)
    ids = tl.where((ids >= 0) & (ids < length) & (ids < limit), ids, 2147483647)
    ordered = tl.sort(ids, descending=False)
    tl.store(
        output + row * TOPK + column,
        tl.where(ordered == 2147483647, -1, ordered),
        column < TOPK,
    )


@triton.jit
def _select_index_tiles(
    input,
    lengths,
    source_ids,
    selected_ids,
    selected_scores,
    width: tl.constexpr,
    output_width: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    FIRST_LEVEL: tl.constexpr,
    limit: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    rank = tl.arange(0, BLOCK)
    length = tl.minimum(tl.load(lengths + row), limit)
    if FIRST_LEVEL and tile * BLOCK >= length:
        tl.store(
            selected_ids + row * output_width + tile * TOPK + rank,
            2147483647,
            rank < TOPK,
        )
        tl.store(
            selected_scores + row * output_width + tile * TOPK + rank,
            -float("inf"),
            rank < TOPK,
        )
    else:
        value = tl.load(input + row * width + col, col < width, other=-float("inf"))
        if FIRST_LEVEL:
            ids = col
            valid = (col < width) & (col < length)
        else:
            ids = tl.load(source_ids + row * width + col, col < width, other=2147483647)
            valid = (col < width) & (ids < length) & (ids >= 0)
        value = tl.where(valid, value, -float("inf"))
        value = tl.where(value == 0, 0.0, value)
        bits = value.to(tl.uint32, bitcast=True)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
        ordered = tl.where(value != value, 0xFFFFFFFF, ordered).to(tl.uint32)
        ids = tl.where(valid, ids, 2147483647).to(tl.uint32)
        keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - ids).to(tl.uint64)
        sorted = tl.sort(keys, descending=True)
        selected_index = (0xFFFFFFFF - (sorted & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        ordered_bits = (sorted >> 32).to(tl.uint32)
        value_bits = tl.where(
            (ordered_bits & 0x80000000) != 0, ordered_bits ^ 0x80000000, ~ordered_bits
        )
        value = value_bits.to(tl.float32, bitcast=True)
        tl.store(
            selected_ids + row * output_width + tile * TOPK + rank,
            selected_index,
            rank < TOPK,
        )
        tl.store(
            selected_scores + row * output_width + tile * TOPK + rank,
            value,
            rank < TOPK,
        )


def stable_sparse_topk(logits, lengths, output, k, limit):
    rows, width = logits.shape
    if width == 0:
        output.fill_(-1)
        return
    if k == 512 and limit == width:
        from .radix_index_topk import radix_index_topk512

        return radix_index_topk512(logits, lengths, output)
    values, source = logits, lengths
    first = True
    tile = 2048 if k <= 1024 else 8192
    order_warps = 1 if rows >= 256 else (2 if k == 512 else 4 if k == 1024 else 8)
    while True:
        block = triton.next_power_of_2(max(k, min(tile, width)))
        tiles = triton.cdiv(width, block)
        next_width = tiles * k
        ids = torch.empty((rows, next_width), device=logits.device, dtype=torch.int32)
        scores = torch.empty(
            (rows, next_width), device=logits.device, dtype=torch.float32
        )
        _select_index_tiles[(rows, tiles)](
            values,
            lengths,
            source,
            ids,
            scores,
            width,
            next_width,
            k,
            block,
            first,
            limit,
            num_warps=8,
        )
        if tiles == 1:
            _order_selected_indices[(rows,)](
                ids,
                lengths,
                output,
                k,
                limit,
                triton.next_power_of_2(k),
                num_warps=order_warps,
            )
            return
        values, source, width, first = scores, ids, next_width, False
