# SPDX-License-Identifier: Apache-2.0
"""Parallelize short MODEL1 batches over sparse positions, then merge online-softmax states."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._metax.ops.sparse_mla_prefill import (
    _attend_page_list,
)


@triton.jit
def _sparse_mla_model1_partial_kernel(
    query,
    main_cache,
    main_indices,
    extra_cache,
    extra_indices,
    partial_out,
    partial_stats,
    query_stride: tl.constexpr,
    page_stride: tl.constexpr,
    extra_page_stride: tl.constexpr,
    index_stride: tl.constexpr,
    extra_index_stride: tl.constexpr,
    main_pages,
    extra_pages,
    PAGE: tl.constexpr,
    EX_PAGE: tl.constexpr,
    MAIN_WIDTH: tl.constexpr,
    EXTRA_WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
    HEADS: tl.constexpr,
    CHUNK: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    heads = tl.program_id(2) * BH + tl.arange(0, BH)
    features = tl.arange(0, 128)
    p = query + row * query_stride + heads[:, None] * 512 + features[None, :]
    q0 = tl.load(p, heads[:, None] < HEADS, other=0.0)
    q1 = tl.load(p + 128, heads[:, None] < HEADS, other=0.0)
    q2 = tl.load(p + 256, heads[:, None] < HEADS, other=0.0)
    q3 = tl.load(p + 384, heads[:, None] < HEADS, other=0.0)
    biggest = tl.full([BH], -float("inf"), tl.float32)
    denom = tl.full([BH], 0, tl.float32)
    acc0 = tl.full([BH, 128], 0, tl.float32)
    acc1 = tl.full([BH, 128], 0, tl.float32)
    acc2 = tl.full([BH, 128], 0, tl.float32)
    acc3 = tl.full([BH, 128], 0, tl.float32)
    if split < triton.cdiv(MAIN_WIDTH, CHUNK):
        start = split * CHUNK
        biggest, denom, acc0, acc1, acc2, acc3 = _attend_page_list(
            q0,
            q1,
            q2,
            q3,
            main_cache,
            main_indices + row * index_stride + start,
            tl.minimum(MAIN_WIDTH - start, CHUNK),
            biggest,
            denom,
            acc0,
            acc1,
            acc2,
            acc3,
            SOFTMAX_SCALE,
            PAGE,
            main_pages,
            page_stride,
            BK,
        )
    else:
        start = (split - triton.cdiv(MAIN_WIDTH, CHUNK)) * CHUNK
        biggest, denom, acc0, acc1, acc2, acc3 = _attend_page_list(
            q0,
            q1,
            q2,
            q3,
            extra_cache,
            extra_indices + row * extra_index_stride + start,
            tl.minimum(EXTRA_WIDTH - start, CHUNK),
            biggest,
            denom,
            acc0,
            acc1,
            acc2,
            acc3,
            SOFTMAX_SCALE,
            EX_PAGE,
            extra_pages,
            extra_page_stride,
            BK,
        )
    base = (row * SPLITS + split) * HEADS + heads
    p = partial_out + base[:, None] * 512 + features[None, :]
    tl.store(p, acc0, heads[:, None] < HEADS)
    tl.store(p + 128, acc1, heads[:, None] < HEADS)
    tl.store(p + 256, acc2, heads[:, None] < HEADS)
    tl.store(p + 384, acc3, heads[:, None] < HEADS)
    tl.store(partial_stats + base * 2, biggest, heads < HEADS)
    tl.store(partial_stats + base * 2 + 1, denom, heads < HEADS)


@triton.jit
def _sparse_mla_model1_merge_kernel(
    partial_out,
    partial_stats,
    sink_ptr,
    output,
    lse_ptr,
    SPLITS: tl.constexpr,
    HEADS: tl.constexpr,
    SPAN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1)
    features = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    splits = tl.arange(0, SPAN)
    offs = (row * SPLITS + splits) * HEADS + heads
    peak = tl.load(partial_stats + offs * 2, splits < SPLITS, other=-float("inf"))
    denom = tl.load(partial_stats + offs * 2 + 1, splits < SPLITS, other=0.0)
    maximum = tl.max(peak, 0)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    fac = tl.exp(peak - safe)
    total = tl.sum(denom * fac, 0)
    lse = safe + tl.log(total)
    if tl.program_id(2) == 0:
        tl.store(lse_ptr + row * HEADS + heads, tl.where(total > 0, lse, float("inf")))
    sink = tl.load(sink_ptr + heads)
    base = tl.maximum(sink, safe)
    alpha = tl.exp(safe - base)
    sink_weight = tl.where(sink == base, 1.0, tl.exp(sink - base))
    weight = tl.where(total > 0, alpha / (total * alpha + sink_weight), 0.0)
    acc = tl.load(
        partial_out + offs[:, None] * 512 + features[None, :],
        (splits < SPLITS)[:, None],
        other=0.0,
    )
    v = tl.sum(acc * fac[:, None], axis=0) * weight
    tl.store(output + (row * HEADS + heads) * 512 + features, v)


def split_decode(
    q,
    cache,
    indices,
    extra_cache,
    extra_indices,
    sink,
    score_scale,
    output,
    lse,
    *,
    chunk=None,
    block_kv=16,
    head_tile=None,
    num_warps=4,
):
    rows = q.shape[0]
    heads = q.shape[2]
    main_width = indices.shape[-1]
    extra_width = 0 if extra_indices is None else extra_indices.shape[-1]
    # Small batches need more workgroups, larger batches amortize longer lists.
    selected_chunk = 32
    if extra_width:
        if rows >= 48:
            selected_chunk = 256
        elif rows >= 32 or rows == 12:
            selected_chunk = 128
        elif rows > 1:
            selected_chunk = 64
    elif rows >= 32:
        selected_chunk = 128 if main_width == 192 else 64
    elif rows > 12 and main_width == 192:
        selected_chunk = 64
    if heads < 32 and main_width == 128:
        if extra_width:
            selected_chunk = 128 if rows <= 16 else 64 if rows <= 64 else 256
        else:
            selected_chunk = 32 if rows <= 64 else 64
    chunk = selected_chunk if chunk is None else chunk
    if head_tile is None:
        head_tile = (
            16 if heads < 32 or rows == 1 or (rows <= 12 and not extra_width) else 32
        )
    splits = triton.cdiv(main_width, chunk) + triton.cdiv(extra_width, chunk)
    partial = torch.empty(
        (rows, splits, heads, 512), device=q.device, dtype=torch.float32
    )
    stats = torch.empty((rows, splits, heads, 2), device=q.device, dtype=torch.float32)
    # Both pointers are valid even for the compile-time empty extra segment.
    other = cache if extra_cache is None else extra_cache
    extra_ids = indices if extra_indices is None else extra_indices
    _sparse_mla_model1_partial_kernel[(rows, splits, triton.cdiv(heads, head_tile))](
        q,
        cache,
        indices,
        other,
        extra_ids,
        partial,
        stats,
        q.stride(0),
        cache.stride(0),
        other.stride(0),
        indices.stride(0),
        extra_ids.stride(0),
        cache.shape[0],
        other.shape[0],
        cache.shape[1],
        other.shape[1],
        main_width,
        extra_width,
        splits,
        heads,
        chunk,
        head_tile,
        block_kv,
        score_scale,
        num_warps=num_warps,
        num_stages=1,
    )
    _sparse_mla_model1_merge_kernel[(rows, heads, 4)](
        partial,
        stats,
        sink,
        output,
        lse,
        splits,
        heads,
        triton.next_power_of_2(splits),
        128,
        num_warps=4,
    )
