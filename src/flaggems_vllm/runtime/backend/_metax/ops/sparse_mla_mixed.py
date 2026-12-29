# SPDX-License-Identifier: Apache-2.0
"""C550 H8 mixed spans with row-specific main and compressed bounds.

Compute independent 16-key score tiles in parallel, then reduce each 128-value
strip in the original tile order. Keep BF16 probability rounding and FP32 sink
normalization identical to the existing sparse prefill implementation.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime.backend._metax.ops.sparse_mla_prefill import _load_kv_128


@triton.jit
def _page_rows(cache, ids, col, length, PAGE: tl.constexpr, pages, stride):
    idx = tl.load(ids + col, col < length, other=-1)
    page = idx // PAGE
    valid = (col < length) & (idx >= 0) & (page < pages)
    offset = tl.where(valid, idx - page * PAGE, 0)
    base = cache + tl.where(valid, page, 0).to(tl.int64) * stride
    return base + offset * 576, base + PAGE * 576 + offset * 8, valid


@triton.jit
def _mixed_qk(
    q,
    cache,
    ids,
    lengths,
    scores,
    q_stride,
    h_stride,
    cache_stride,
    id_stride,
    page_count,
    BASE: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * 16 + tl.arange(0, 16)
    head = tl.arange(0, 16)
    length = tl.minimum(tl.maximum(tl.load(lengths + row), 0), WIDTH)
    if tl.program_id(1) * 16 < length:
        pos, scale, valid = _page_rows(
            cache, ids + row * id_stride, col, length, PAGE, page_count, cache_stride
        )
        feat = tl.arange(0, 128)
        query = q + row * q_stride + head[:, None] * h_stride + feat[None, :]
        q0 = tl.load(query, head[:, None] < 8, 0.0)
        q1 = tl.load(query + 128, head[:, None] < 8, 0.0)
        q2 = tl.load(query + 256, head[:, None] < 8, 0.0)
        q3 = tl.load(query + 384, head[:, None] < 8, 0.0)
        value = tl.dot(q0, _load_kv_128(pos, scale, valid, 0), out_dtype=tl.float32)
        value = tl.dot(
            q1, _load_kv_128(pos, scale, valid, 1), value, out_dtype=tl.float32
        )
        value = tl.dot(
            q2, _load_kv_128(pos, scale, valid, 2), value, out_dtype=tl.float32
        )
        value = tl.dot(
            q3, _load_kv_128(pos, scale, valid, 3), value, out_dtype=tl.float32
        )
        score = tl.where(valid[None, :], value * SCALE, -float("inf"))
        tl.store(
            scores + (row * 8 + head[:, None]) * STRIDE + BASE + col[None, :],
            score,
            head[:, None] < 8,
        )


@triton.jit
def _fold_value(
    cache,
    ids,
    length,
    scores,
    head,
    row,
    page_count,
    cache_stride,
    running_max,
    running_sum,
    acc,
    BASE: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    FOLD: tl.constexpr,
):
    for tile in range(tl.cdiv(length, 16)):
        col = tile * 16 + tl.arange(0, 16)
        data, scale, valid = _page_rows(
            cache, ids, col, length, PAGE, page_count, cache_stride
        )
        score = tl.load(
            scores + (row * 8 + head[:, None]) * STRIDE + BASE + col[None, :],
            head[:, None] < 8,
            other=-float("inf"),
        )
        high = tl.maximum(running_max, tl.max(score, axis=1))
        norm = tl.where(high == -float("inf"), 0.0, high)
        prob = tl.exp(score - norm[:, None])
        alpha = tl.exp(running_max - norm)
        running_sum = running_sum * alpha + tl.sum(prob, axis=1)
        val = _load_kv_128(data, scale, valid, FOLD)
        acc = tl.dot(
            prob.to(tl.bfloat16),
            tl.trans(val),
            acc * alpha[:, None],
            out_dtype=tl.float32,
        )
        running_max = high
    return running_max, running_sum, acc


@triton.jit
def _fold_two_lists(
    sliding_cache,
    extra_cache,
    sliding_ids,
    extra_ids,
    sliding_lengths,
    extra_lengths,
    sink,
    scores,
    out,
    lse,
    sliding_page_stride,
    extra_page_stride,
    sliding_index_stride,
    extra_index_stride,
    sliding_pages,
    extra_pages,
    out_row_stride,
    out_head_stride,
    lse_row_stride,
    lse_head_stride,
    SLIDING_PAGE: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    SLIDING_WIDTH: tl.constexpr,
    EXTRA_WIDTH: tl.constexpr,
    FOLD: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.arange(0, 16)
    feat = tl.arange(0, 128)
    running_max = tl.full((16,), -float("inf"), tl.float32)
    running_sum = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, 128), tl.float32)
    running_max, running_sum, acc = _fold_value(
        sliding_cache,
        sliding_ids + row * sliding_index_stride,
        tl.minimum(tl.maximum(tl.load(sliding_lengths + row), 0), SLIDING_WIDTH),
        scores,
        head,
        row,
        sliding_pages,
        sliding_page_stride,
        running_max,
        running_sum,
        acc,
        0,
        SLIDING_PAGE,
        SLIDING_WIDTH + EXTRA_WIDTH,
        FOLD,
    )
    running_max, running_sum, acc = _fold_value(
        extra_cache,
        extra_ids + row * extra_index_stride,
        tl.minimum(tl.maximum(tl.load(extra_lengths + row), 0), EXTRA_WIDTH),
        scores,
        head,
        row,
        extra_pages,
        extra_page_stride,
        running_max,
        running_sum,
        acc,
        SLIDING_WIDTH,
        EXTRA_PAGE,
        SLIDING_WIDTH + EXTRA_WIDTH,
        FOLD,
    )
    valid = running_max != -float("inf")
    logsumexp = running_max + tl.log(running_sum)
    if FOLD == 0:
        tl.store(
            lse + row * lse_row_stride + head * lse_head_stride,
            tl.where(valid, logsumexp, float("inf")),
            head < 8,
        )
    factor = tl.exp(running_max) / (
        tl.exp(logsumexp) + tl.exp(tl.load(sink + head, head < 8, other=0.0))
    )
    tl.store(
        out
        + row * out_row_stride
        + head[:, None] * out_head_stride
        + FOLD * 128
        + feat[None, :],
        acc * tl.where(valid, factor, 0.0)[:, None],
        head[:, None] < 8,
    )


@triton.jit
def _mixed_pv(
    sliding_cache,
    extra_cache,
    sliding_ids,
    extra_ids,
    sliding_lengths,
    extra_lengths,
    sink,
    scores,
    out,
    lse,
    sliding_page_stride,
    extra_page_stride,
    sliding_index_stride,
    extra_index_stride,
    sliding_pages,
    extra_pages,
    out_row_stride,
    out_head_stride,
    lse_row_stride,
    lse_head_stride,
    SLIDING_PAGE: tl.constexpr,
    EXTRA_PAGE: tl.constexpr,
    SLIDING_WIDTH: tl.constexpr,
    EXTRA_WIDTH: tl.constexpr,
):
    fold = tl.program_id(1)
    if fold == 0:
        _fold_two_lists(
            sliding_cache,
            extra_cache,
            sliding_ids,
            extra_ids,
            sliding_lengths,
            extra_lengths,
            sink,
            scores,
            out,
            lse,
            sliding_page_stride,
            extra_page_stride,
            sliding_index_stride,
            extra_index_stride,
            sliding_pages,
            extra_pages,
            out_row_stride,
            out_head_stride,
            lse_row_stride,
            lse_head_stride,
            SLIDING_PAGE,
            EXTRA_PAGE,
            SLIDING_WIDTH,
            EXTRA_WIDTH,
            0,
        )
    elif fold == 1:
        _fold_two_lists(
            sliding_cache,
            extra_cache,
            sliding_ids,
            extra_ids,
            sliding_lengths,
            extra_lengths,
            sink,
            scores,
            out,
            lse,
            sliding_page_stride,
            extra_page_stride,
            sliding_index_stride,
            extra_index_stride,
            sliding_pages,
            extra_pages,
            out_row_stride,
            out_head_stride,
            lse_row_stride,
            lse_head_stride,
            SLIDING_PAGE,
            EXTRA_PAGE,
            SLIDING_WIDTH,
            EXTRA_WIDTH,
            1,
        )
    elif fold == 2:
        _fold_two_lists(
            sliding_cache,
            extra_cache,
            sliding_ids,
            extra_ids,
            sliding_lengths,
            extra_lengths,
            sink,
            scores,
            out,
            lse,
            sliding_page_stride,
            extra_page_stride,
            sliding_index_stride,
            extra_index_stride,
            sliding_pages,
            extra_pages,
            out_row_stride,
            out_head_stride,
            lse_row_stride,
            lse_head_stride,
            SLIDING_PAGE,
            EXTRA_PAGE,
            SLIDING_WIDTH,
            EXTRA_WIDTH,
            2,
        )
    else:
        _fold_two_lists(
            sliding_cache,
            extra_cache,
            sliding_ids,
            extra_ids,
            sliding_lengths,
            extra_lengths,
            sink,
            scores,
            out,
            lse,
            sliding_page_stride,
            extra_page_stride,
            sliding_index_stride,
            extra_index_stride,
            sliding_pages,
            extra_pages,
            out_row_stride,
            out_head_stride,
            lse_row_stride,
            lse_head_stride,
            SLIDING_PAGE,
            EXTRA_PAGE,
            SLIDING_WIDTH,
            EXTRA_WIDTH,
            3,
        )


def mixed_sparse_attention(
    q,
    sliding_cache,
    sliding_ids,
    extra_cache,
    extra_ids,
    sliding_lengths,
    extra_lengths,
    sink,
    scale,
    out,
    lse,
):
    rows = q.shape[0]
    sw = sliding_ids.shape[-1]
    ew = extra_ids.shape[-1]
    width = sw + ew
    scores = torch.empty((rows, 8, width), device=q.device, dtype=torch.float32)
    for cache, ids, length, base in [
        (sliding_cache, sliding_ids, sliding_lengths, 0),
        (extra_cache, extra_ids, extra_lengths, sw),
    ]:
        _mixed_qk[(rows, ids.shape[-1] // 16)](
            q,
            cache,
            ids,
            length,
            scores,
            q.stride(0),
            q.stride(2),
            cache.stride(0),
            ids.stride(0),
            cache.shape[0],
            base,
            ids.shape[-1],
            width,
            cache.shape[1],
            scale,
            num_warps=4,
            num_stages=1,
        )
    _mixed_pv[(rows, 4)](
        sliding_cache,
        extra_cache,
        sliding_ids,
        extra_ids,
        sliding_lengths,
        extra_lengths,
        sink,
        scores,
        out,
        lse,
        sliding_cache.stride(0),
        extra_cache.stride(0),
        sliding_ids.stride(0),
        extra_ids.stride(0),
        sliding_cache.shape[0],
        extra_cache.shape[0],
        out.stride(0),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        sliding_cache.shape[1],
        extra_cache.shape[1],
        sw,
        ew,
        num_warps=4,
        num_stages=1,
    )
