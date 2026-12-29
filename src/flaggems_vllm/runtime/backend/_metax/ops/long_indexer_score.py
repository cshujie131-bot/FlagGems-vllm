# SPDX-License-Identifier: Apache-2.0
"""C550 reindex scores over the selected eight-token blocks only."""

import triton
import triton.language as tl


@triton.jit
def _candidate_indexer_score(
    query,
    cache,
    weights,
    lengths,
    table,
    candidates,
    scores,
    width: tl.constexpr,
    page_stride,
    table_stride,
    num_pages,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    compact_slots=None,
    COMPACT_WIDTH: tl.constexpr = 0,
):
    row = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, TILE)
    slots = tl.program_id(0) * (TILE // 8) + lane // 8
    blocks = tl.load(candidates + row * 2048 + slots).to(tl.int64)
    position = tl.maximum(blocks, 0) * 8 + lane % 8
    length = tl.minimum(tl.load(lengths + row), width)
    dest = scores + row * width + position
    if COMPACT_WIDTH:
        slot = tl.load(compact_slots + row * 2048 + slots)
        dest = scores + row * COMPACT_WIDTH + tl.maximum(slot, 0) * 8 + lane % 8
    valid = (blocks >= 0) & (position < length)
    if tl.sum(valid.to(tl.int32), 0) > 0:
        channel = tl.arange(0, 128)
        head = tl.arange(0, 32)
        physical = tl.load(
            table + row * table_stride + position // PAGE, mask=valid, other=0
        )
        physical = tl.minimum(tl.maximum(physical, 0), num_pages - 1)
        base = cache + physical.to(tl.int64) * page_stride
        offset = tl.where(valid, position % PAGE, 0)
        raw = tl.load(base[:, None] + offset[:, None] * 128 + channel[None, :])
        key = raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        raw_q = tl.load(query + row * 4096 + head[:, None] * 128 + channel[None, :])
        q = raw_q.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        scale = tl.load((base + PAGE * 128).to(tl.pointer_type(tl.float32)) + offset)
        weight = tl.load(weights + row * 32 + head)
        dots = tl.dot(q, tl.trans(key))
        score = tl.sum(tl.maximum(dots * scale[None, :], 0.0) * weight[:, None], 0)
        tl.store(dest, score, valid)
