# SPDX-License-Identifier: Apache-2.0
"""Stable K512 radix selection for C550 sparse-index rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _radix_index_tile(
    scores,
    lengths,
    source_ids,
    output_scores,
    output_ids,
    WIDTH: tl.constexpr,
    NEXT_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    FIRST: tl.constexpr,
    LAST: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    column = tile * BLOCK + lane
    length = tl.load(lengths + row)
    dest = row * NEXT_WIDTH + tile * K
    if FIRST and tile * BLOCK >= length:
        tl.store(output_ids + dest + lane, -1, lane < K)
        if not LAST:
            tl.store(output_scores + dest + lane, -float("inf"), lane < K)
    else:
        value = tl.load(
            scores + row * WIDTH + column, column < WIDTH, other=-float("inf")
        )
        if FIRST:
            index = column
        else:
            index = tl.load(source_ids + row * WIDTH + column, column < WIDTH, other=-1)
        valid = (column < WIDTH) & (index >= 0) & (index < length)
        bits = tl.where(value == 0, 0.0, value).to(tl.uint32, bitcast=True)
        keys = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
        keys = tl.where(value != value, 0xFFFFFFFF, keys).to(tl.uint32)
        count = tl.sum(valid.to(tl.int32), 0)
        keep = valid
        if count > K:
            eligible = valid
            needed = tl.full((), K, tl.int32)
            above = tl.full((BLOCK,), False, tl.int1)
            bins = tl.arange(0, 256)
            for i in tl.static_range(4):
                digit = ((keys >> (24 - 8 * i)) & 255).to(tl.int32)
                histogram = tl.histogram(tl.where(eligible, digit, 256), 256)
                suffix = tl.cumsum(histogram, 0, reverse=True)
                cutoff = tl.max(tl.where(suffix >= needed, bins, -1), 0)
                above = above | (eligible & (digit > cutoff))
                needed -= tl.sum(tl.where(bins > cutoff, histogram, 0), 0)
                eligible = eligible & (digit == cutoff)
            # Each tile preserves logical ID order, including across merge levels.
            keep = above | (eligible & (tl.cumsum(eligible.to(tl.int32), 0) <= needed))
        pos = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(output_ids + dest + pos, index, keep)
        pad = (lane < K) & (lane >= count)
        tl.store(output_ids + dest + lane, -1, pad)
        if not LAST:
            tl.store(output_scores + dest + pos, value, keep)
            tl.store(output_scores + dest + lane, -float("inf"), pad)


def radix_index_topk512(logits, lengths, output, *, long_tiles=True):
    rows, width = logits.shape
    source_ids = lengths
    first = True
    tile = 4096 if long_tiles and rows >= 256 and width >= 32768 else 2048
    while True:
        block = triton.next_power_of_2(max(512, min(tile, width)))
        tiles = triton.cdiv(width, block)
        next_width = tiles * 512
        last = tiles == 1
        ids = (
            output
            if last
            else torch.empty(
                (rows, next_width), device=logits.device, dtype=torch.int32
            )
        )
        values = logits if last else logits.new_empty((rows, next_width))
        _radix_index_tile[(rows, tiles)](
            logits,
            lengths,
            source_ids,
            values,
            ids,
            width,
            next_width,
            block,
            512,
            first,
            last,
            num_warps=8,
        )
        if last:
            return
        logits, source_ids, width, first = values, ids, next_width, False
