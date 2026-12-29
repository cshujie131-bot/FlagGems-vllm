# SPDX-License-Identifier: Apache-2.0
"""C550 sparse prefill over 512-feature MODEL1 pages, in 128-feature strips."""

import triton
import triton.language as tl


@triton.jit
def _load_kv_128(data, scale, valid, GROUP: tl.constexpr):
    # The last group contains 64 FP8 NoPE and 64 stored BF16 RoPE values.
    features = tl.arange(0, 128)
    scale_low = tl.load(scale + 2 * GROUP, valid, other=127)
    bound = 128 if GROUP < 3 else 64
    scale_high = (
        tl.load(scale + 2 * GROUP + 1, valid, other=127) if GROUP < 3 else scale_low
    )
    factor = tl.where(features[:, None] < 64, scale_low[None, :], scale_high[None, :])
    factor = (factor.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    fp8_bytes = tl.load(
        data[None, :] + 128 * GROUP + features[:, None],
        valid[None, :] & (features[:, None] < bound),
        other=0,
        cache_modifier=".cg",
    )
    values = (fp8_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32) * factor).to(
        tl.bfloat16
    )
    if GROUP == 3:
        rope = (data + 448).to(tl.pointer_type(tl.bfloat16))
        rotary = tl.load(
            rope[None, :] + features[:, None] - 64,
            valid[None, :] & (features[:, None] >= 64),
            other=0.0,
            cache_modifier=".cg",
        )
        values = tl.where(features[:, None] < 64, values, rotary)
    return values


@triton.jit
def _attend_page_list(
    q0,
    q1,
    q2,
    q3,
    cache,
    ids,
    length,
    max_log,
    sum_exp,
    acc0,
    acc1,
    acc2,
    acc3,
    softmax_scale: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    num_pages,
    page_stride,
    BK: tl.constexpr,
):
    for block in range(tl.cdiv(length, BK)):
        col = block * BK + tl.arange(0, BK)
        index = tl.load(ids + col, col < length, other=-1)
        page = index // PAGE_SIZE
        valid = (col < length) & (index >= 0) & (page < num_pages)
        row = tl.where(valid, index - page * PAGE_SIZE, 0)
        base = cache + tl.where(valid, page, 0).to(tl.int64) * page_stride
        data = base + row * 576
        scale = base + PAGE_SIZE * 576 + row * 8
        v0 = _load_kv_128(data, scale, valid, 0)
        v1 = _load_kv_128(data, scale, valid, 1)
        v2 = _load_kv_128(data, scale, valid, 2)
        v3 = _load_kv_128(data, scale, valid, 3)
        score = tl.dot(q0, v0, out_dtype=tl.float32)
        score = tl.dot(q1, v1, score, out_dtype=tl.float32)
        score = tl.dot(q2, v2, score, out_dtype=tl.float32)
        score = tl.dot(q3, v3, score, out_dtype=tl.float32)
        score = tl.where(valid[None, :], score * softmax_scale, -float("inf"))
        row_max = tl.maximum(max_log, tl.max(score, axis=1))
        # Rescale the prior online softmax as the running maximum changes.
        # An all-invalid block may precede a valid extra-cache block.
        normalizer = tl.where(row_max == -float("inf"), 0.0, row_max)
        prob = tl.exp(score - normalizer[:, None])
        alpha = tl.exp(max_log - normalizer)
        sum_exp = sum_exp * alpha + tl.sum(prob, axis=1)
        prob = prob.to(tl.bfloat16)
        acc0 = tl.dot(prob, tl.trans(v0), acc0 * alpha[:, None], out_dtype=tl.float32)
        acc1 = tl.dot(prob, tl.trans(v1), acc1 * alpha[:, None], out_dtype=tl.float32)
        acc2 = tl.dot(prob, tl.trans(v2), acc2 * alpha[:, None], out_dtype=tl.float32)
        acc3 = tl.dot(prob, tl.trans(v3), acc3 * alpha[:, None], out_dtype=tl.float32)
        max_log = row_max
    return max_log, sum_exp, acc0, acc1, acc2, acc3


@triton.jit
def _sparse_mla_model1_prefill_kernel(
    q,
    kv,
    indices,
    extra_kv,
    extra_indices,
    attn_sink,
    topk_length,
    extra_topk_length,
    sm_scale: tl.constexpr,
    output,
    lse,
    q_batch_stride,
    q_seq_stride,
    q_head_stride,
    page_stride,
    index_batch_stride,
    index_seq_stride,
    extra_page_stride,
    extra_index_batch_stride,
    extra_index_seq_stride,
    out_batch_stride,
    out_seq_stride,
    out_head_stride,
    lse_batch_stride,
    lse_head_stride,
    SQ,
    HQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    EXTRA_PAGE_SIZE: tl.constexpr,
    num_pages,
    num_extra_pages,
    TOPK: tl.constexpr,
    EXTRA_TOPK: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_LENGTH: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_EXTRA_LENGTH: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // (SQ * tl.cdiv(HQ, BH))
    seq_index = (pid // tl.cdiv(HQ, BH)) % SQ
    heads = pid % tl.cdiv(HQ, BH) * BH + tl.arange(0, BH)
    features = tl.arange(0, 128)
    query_ptr = (
        q
        + row.to(tl.int64) * q_batch_stride
        + seq_index * q_seq_stride
        + heads[:, None] * q_head_stride
        + features[None, :]
    )
    q0 = tl.load(query_ptr, heads[:, None] < HQ, other=0.0)
    q1 = tl.load(query_ptr + 128, heads[:, None] < HQ, other=0.0)
    q2 = tl.load(query_ptr + 256, heads[:, None] < HQ, other=0.0)
    q3 = tl.load(query_ptr + 384, heads[:, None] < HQ, other=0.0)
    row_max = tl.full((BH,), -float("inf"), tl.float32)
    sum_exp = tl.full((BH,), 0, tl.float32)
    acc0 = tl.full((BH, 128), 0, tl.float32)
    acc1 = tl.full((BH, 128), 0, tl.float32)
    acc2 = tl.full((BH, 128), 0, tl.float32)
    acc3 = tl.full((BH, 128), 0, tl.float32)
    main_length = tl.load(topk_length + row) if HAS_LENGTH else TOPK
    row_max, sum_exp, acc0, acc1, acc2, acc3 = _attend_page_list(
        q0,
        q1,
        q2,
        q3,
        kv,
        indices + row.to(tl.int64) * index_batch_stride + seq_index * index_seq_stride,
        main_length,
        row_max,
        sum_exp,
        acc0,
        acc1,
        acc2,
        acc3,
        sm_scale,
        PAGE_SIZE,
        num_pages,
        page_stride,
        BK,
    )
    if HAS_EXTRA:
        extra_length = (
            tl.load(extra_topk_length + row) if HAS_EXTRA_LENGTH else EXTRA_TOPK
        )
        row_max, sum_exp, acc0, acc1, acc2, acc3 = _attend_page_list(
            q0,
            q1,
            q2,
            q3,
            extra_kv,
            extra_indices
            + row.to(tl.int64) * extra_index_batch_stride
            + seq_index * extra_index_seq_stride,
            extra_length,
            row_max,
            sum_exp,
            acc0,
            acc1,
            acc2,
            acc3,
            sm_scale,
            EXTRA_PAGE_SIZE,
            num_extra_pages,
            extra_page_stride,
            BK,
        )
    # The attention sink contributes to normalization but has no value vector.
    valid = row_max != -float("inf")
    logsumexp = row_max + tl.log(sum_exp)
    tl.store(
        lse + row.to(tl.int64) * lse_batch_stride + heads * lse_head_stride + seq_index,
        tl.where(valid, logsumexp, float("inf")),
        heads < HQ,
    )
    if HAS_SINK:
        factor = tl.exp(row_max) / (
            tl.exp(logsumexp)
            + tl.exp(tl.load(attn_sink + heads, heads < HQ, other=0.0))
        )
    else:
        factor = 1.0 / sum_exp
    weight = tl.where(valid, factor, 0.0)
    output_ptr = (
        output
        + row.to(tl.int64) * out_batch_stride
        + seq_index * out_seq_stride
        + heads[:, None] * out_head_stride
        + features[None, :]
    )
    tl.store(output_ptr, acc0 * weight[:, None], heads[:, None] < HQ)
    tl.store(output_ptr + 128, acc1 * weight[:, None], heads[:, None] < HQ)
    tl.store(output_ptr + 256, acc2 * weight[:, None], heads[:, None] < HQ)
    tl.store(output_ptr + 384, acc3 * weight[:, None], heads[:, None] < HQ)
