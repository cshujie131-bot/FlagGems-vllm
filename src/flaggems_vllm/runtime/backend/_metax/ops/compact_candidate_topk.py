"""K512 selection over the distinct eight-token blocks of a C550 long reindex row."""

import torch
import triton
import triton.language as tl

from .long_indexer_score import _candidate_indexer_score
from .radix_index_topk import radix_index_topk512


@triton.jit
def _make_compact_blocks(
    src,
    lengths,
    out,
    nvalid,
    LIMIT: tl.constexpr,
    SLOTS: tl.constexpr,
    reverse=None,
    WRITE_REVERSE: tl.constexpr = False,
):
    row = tl.program_id(0)
    lane = tl.arange(0, 4096)
    length = tl.maximum(0, tl.minimum(tl.load(lengths + row), LIMIT))
    cap = tl.cdiv(length, 8)
    candidate = tl.load(src + row * 2048 + lane, lane < 2048, other=-1)
    scored = (lane < 2048) & (candidate >= 0) & (candidate < cap)
    prefix = lane - 2048
    fallback = (prefix >= 0) & (prefix < 64) & (prefix < cap)
    sentinel = 2147483647
    key = tl.where(
        scored,
        candidate * 4096 + lane,
        tl.where(fallback, prefix * 4096 + lane, sentinel),
    )
    key = tl.sort(key, descending=False)
    block = key // 4096
    source = key % 4096
    preceding = tl.gather(block, tl.maximum(lane - 1, 0), 0)
    keep = (key < sentinel) & ((lane == 0) | (preceding != block))
    dst = tl.cumsum(keep.to(tl.int32), 0) - 1
    # Negative encoding denotes an implicit -inf prefix block. This covers
    # dense TopK's smallest logical IDs when fewer than K scores beat -inf.
    encoded = tl.where(source < 2048, block, -2 - block)
    if WRITE_REVERSE:
        tl.store(reverse + row * 2048 + source, dst, (source < 2048) & (key < sentinel))
    tl.store(out + row * SLOTS + dst, encoded, keep)
    token_count = tl.sum(tl.where(keep, tl.minimum(8, length - block * 8), 0), 0)
    tl.store(nvalid + row, token_count)


@triton.jit
def _score_compact(
    query,
    cache,
    weights,
    lengths,
    tables,
    blocks,
    valid_length,
    logits,
    LIMIT: tl.constexpr,
    SLOTS: tl.constexpr,
    page_stride,
    table_stride,
    num_pages,
    TILE: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    n = tl.load(valid_length + row)
    width = SLOTS * 8
    token = col < width
    enc = tl.load(blocks + row * SLOTS + col // 8, mask=(col < n) & token, other=-1)
    position = tl.maximum(enc, 0) * 8 + col % 8
    valid = (
        (col < n) & (enc >= 0) & (position < tl.minimum(LIMIT, tl.load(lengths + row)))
    )
    val = tl.full((TILE,), -float("inf"), tl.float32)
    if tl.sum(valid.to(tl.int32), 0) > 0:
        channel = tl.arange(0, 128)
        head = tl.arange(0, 32)
        physical = tl.load(
            tables + row * table_stride + position // 64, mask=valid, other=0
        )
        physical = tl.minimum(tl.maximum(physical, 0), num_pages - 1)
        base = cache + physical.to(tl.int64) * page_stride
        offset = tl.where(valid, position % 64, 0)
        raw = tl.load(base[:, None] + offset[:, None] * 128 + channel[None, :])
        key = raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        raw_q = tl.load(query + row * 4096 + head[:, None] * 128 + channel[None, :])
        q = raw_q.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        scale = tl.load((base + 64 * 128).to(tl.pointer_type(tl.float32)) + offset)
        weight = tl.load(weights + row * 32 + head)
        dots = tl.dot(q, tl.trans(key))
        score = tl.sum(tl.maximum(dots * scale[None, :], 0.0) * weight[:, None], 0)
        val = tl.where(valid, score, val)
    tl.store(logits + row * width + col, val, mask=token)


@triton.jit
def _restore_logical_ids(ids, blocks, SLOTS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    value = tl.load(ids + row * 512 + col)
    block = tl.load(
        blocks + row * SLOTS + tl.maximum(value, 0) // 8, mask=value >= 0, other=-2
    )
    block = tl.where(block >= 0, block, -block - 2)
    tl.store(ids + row * 512 + col, tl.where(value >= 0, block * 8 + (value % 8), -1))


@triton.jit
def _gather_dense(
    dense,
    blocks,
    nvalid,
    compact,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    size = SLOTS * 8
    valid = (col < tl.load(nvalid + row)) & (col < size)
    block = tl.load(blocks + row * SLOTS + col // 8, valid, other=-2)
    logical = tl.where(block >= 0, block, -block - 2) * 8 + col % 8
    score = tl.load(
        dense + row * WIDTH + logical, valid & (block >= 0), other=-float("inf")
    )
    tl.store(compact + row * size + col, score, col < size)


def compact_candidate_topk512(
    values,
    cache,
    weights,
    lengths,
    tables,
    candidates,
    width,
    output,
    tile=64,
    dense=None,
):
    rows = values.shape[0]
    if (
        values.dtype != torch.float8_e4m3fn
        or not values.is_contiguous()
        or values.numel() != rows * 4096
        or candidates.shape != (rows, 2048)
        or candidates.dtype != torch.int32
        or not candidates.is_contiguous()
        or output.shape != (rows, 512)
        or output.dtype != torch.int32
        or not output.is_contiguous()
        or lengths.numel() != rows
        or lengths.dtype != torch.int32
        or not lengths.is_contiguous()
        or cache.shape[1:] != (64, 1, 132)
        or cache.dtype != torch.uint8
        or weights.shape != (rows, 32)
        or weights.dtype != torch.float32
        or not weights.is_contiguous()
        or tables.shape[0] != rows
        or tables.stride(1) != 1
        or tables.shape[1] * 64 < width
        or tile not in (32, 64, 128, 256, 1, 2)
    ):
        raise ValueError("unsupported compact reindex layout")
    if rows == 0:
        return output
    slots = 2112
    blocks = torch.empty((rows, slots), device=values.device, dtype=torch.int32)
    valid = torch.empty(rows, device=values.device, dtype=torch.int32)
    scores = torch.empty((rows, slots * 8), device=values.device, dtype=torch.float32)
    reverse = torch.empty_like(candidates) if tile == 2 else None
    _make_compact_blocks[(rows,)](
        candidates,
        lengths,
        blocks,
        valid,
        width,
        slots,
        reverse,
        tile == 2,
        num_warps=8,
    )
    if tile == 1:
        if dense is None or dense.shape != (rows, width):
            raise ValueError("dense reference score layout is required")
        _gather_dense[(triton.cdiv(slots * 8, 256), rows)](
            dense, blocks, valid, scores, width, slots, 256
        )
    elif tile == 2:
        scores.fill_(-float("inf"))
        _candidate_indexer_score[(16384 // 64, rows)](
            values.view(torch.uint8),
            cache,
            weights,
            lengths,
            tables,
            candidates,
            scores,
            width,
            cache.stride(0),
            tables.stride(0),
            cache.shape[0],
            64,
            64,
            reverse,
            slots * 8,
            num_warps=4,
            num_stages=1,
        )
    else:
        _score_compact[(triton.cdiv(slots * 8, tile), rows)](
            values.view(torch.uint8),
            cache,
            weights,
            lengths,
            tables,
            blocks,
            valid,
            scores,
            width,
            slots,
            cache.stride(0),
            tables.stride(0),
            cache.shape[0],
            tile,
            num_warps=4,
            num_stages=1,
        )
    radix_index_topk512(scores, valid, output)
    _restore_logical_ids[(rows,)](output, blocks, slots, num_warps=4)
    return output
