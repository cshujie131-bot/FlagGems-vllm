# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact valid expert rows and reuse native continuous grouped GEMMs."""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner


@triton.jit
def _assign_routes(
    ids,
    prefix,
    counters,
    routes,
    inverse,
    n,
    total,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(ids + pos, pos < n, other=-1).to(tl.int32)
    valid = (pos < n) & (expert >= 0) & (expert < E)
    safe = tl.where(valid, expert, 0)
    local = tl.atomic_add(counters + safe, 1, mask=valid, sem="relaxed")
    start = tl.load(prefix + safe, valid, other=0)
    slot = start + local
    owned = valid & (slot < total)
    tl.store(inverse + pos, tl.where(owned, slot, -1), pos < n)
    tl.store(routes + slot, pos, owned)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w4a8_grouped_pack"), key=["H", "ROWS_BUCKET"]
)
@triton.jit
def _pack_rows(
    q,
    scale,
    routes,
    out,
    out_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    ROWS_BUCKET: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    source = tl.load(routes + row) // K
    value = tl.load(q + source * H + col, col < H, other=0)
    tl.store(out + row * H + col, value, col < H)
    if tl.program_id(1) == 0:
        tl.store(out_scale + row, tl.load(scale + source))


@triton.jit
def _fold_scales(scale, weights, routes, out, total, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    route = tl.load(routes + row, row < total, other=0)
    value = tl.load(scale + row, row < total, other=0) * tl.load(
        weights + route, row < total, other=0
    )
    tl.store(out + row, value, row < total)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w4a8_grouped_reduce"),
    key=["H", "K", "ROWS_BUCKET"],
)
@triton.jit
def _reduce_routes(
    data,
    inverse,
    out,
    H: tl.constexpr,
    K: tl.constexpr,
    ROWS_BUCKET: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.full((BLOCK_H,), 0, tl.float32)
    for j in tl.static_range(0, K, 2):
        row0 = tl.load(inverse + token * K + j)
        p0 = tl.load(data + row0 * H + col, (row0 >= 0) & (col < H), other=0).to(
            tl.float32
        )
        if j + 1 < K:
            row1 = tl.load(inverse + token * K + j + 1)
            p1 = tl.load(data + row1 * H + col, (row1 >= 0) & (col < H), other=0).to(
                tl.float32
            )
            acc += p0 + p1
        else:
            acc += p0
    tl.store(out + token * H + col, acc, col < H)


@lru_cache(maxsize=None)
def _gemms(device, stream, experts):
    from mctlassEx import ContinuousGroupedGEMM

    indices = torch.tensor(
        list(range(experts)), device=torch.device("cuda", device), dtype=torch.int32
    )
    return ContinuousGroupedGEMM(), ContinuousGroupedGEMM(), indices


def fused_experts_w4a8_grouped(
    x,
    w1,
    w2,
    topk_weights,
    topk_ids,
    s1,
    s2,
    tokens_per_expert,
    *,
    clamp_limit=10.0,
    input_scale=None,
    fp32_output=False,
):
    import flaggems_vllm as fgv

    expected_dtype = torch.bfloat16 if input_scale is None else torch.int8
    if x.device.type != "cuda" or x.dtype != expected_dtype or x.ndim != 2:
        raise NotImplementedError(
            "expected MetaX BF16 or prequantized INT8 [M,H] input"
        )
    if input_scale is not None and (
        input_scale.dtype != torch.float32
        or input_scale.device != x.device
        or input_scale.shape != (x.shape[0], 1)
        or not input_scale.is_contiguous()
    ):
        raise ValueError(
            "prequantized grouped input requires contiguous FP32 [M,1] scales"
        )
    if torch.cuda.is_current_stream_capturing():
        raise NotImplementedError("CPU-count grouped experts are eager-only")
    if (
        w1.ndim != 3
        or w2.ndim != 3
        or w1.dtype != torch.int32
        or w2.dtype != torch.int32
    ):
        raise TypeError("expert weights must be packed INT32 tensors")
    m, h = x.shape
    e, twice_i, packed_h = w1.shape
    i = twice_i // 2
    if (
        e <= 0
        or h <= 0
        or i <= 0
        or twice_i != 2 * i
        or h % 8
        or i % 32
        or packed_h * 8 != h
        or w2.shape != (e, h, i // 8)
    ):
        raise ValueError("incompatible packed expert dimensions")
    if topk_ids.ndim != 2 or topk_ids.shape[0] != m or topk_ids.shape[1] <= 0:
        raise ValueError("IDs must be [M,positive K]")
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype != torch.float32
    ):
        raise TypeError("expected integer local IDs and FP32 route weights")
    if (
        topk_weights.shape != topk_ids.shape
        or s1.shape != (e, 1, twice_i)
        or s2.shape != (e, 1, h)
    ):
        raise ValueError("invalid routing or channel-scale dimensions")
    if s1.dtype != torch.float32 or s2.dtype != torch.float32:
        raise TypeError("channel scales must be FP32")
    tensors = (x, w1, w2, topk_weights, topk_ids, s1, s2)
    if any(t.device != x.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous on the same device")
    if not math.isfinite(clamp_limit) or clamp_limit <= 0:
        raise ValueError("clamp limit must be finite and positive")
    counts = tuple(tokens_per_expert)
    if len(counts) != e or any(not isinstance(v, int) or v < 0 for v in counts):
        raise ValueError("expected one nonnegative CPU integer count per expert")
    total = sum(counts)
    k = topk_ids.shape[1]
    if total > m * k:
        raise ValueError("expert counts exceed the number of routes")
    output_dtype = torch.float32 if fp32_output else torch.bfloat16
    if not m or not total:
        return torch.zeros_like(x, dtype=output_dtype)
    if total == m * k and not fp32_output:
        # There are no invalid route slots to remove. Preserve the native
        # routed kernel, which is faster for this dense structural case.
        return fgv.fused_experts_w4a8(
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            s1,
            s2,
            clamp_limit=clamp_limit,
            input_scale=input_scale,
        )
    output = torch.empty_like(x, dtype=output_dtype)
    up = torch.empty((total, twice_i), device=x.device, dtype=torch.bfloat16)
    down = torch.empty((total, h), device=x.device, dtype=torch.bfloat16)
    b1, b2 = w1.view(torch.quint4x2), w2.view(torch.quint4x2)
    # Continuous grouped selects channel scaling from dimension one.
    s1 = s1.view(e, twice_i)
    s2 = s2.view(e, h)
    op1, op2, weight_indices = _gemms(
        x.device.index, torch.cuda.current_stream().cuda_stream, e
    )
    # Resolve native images/tiles before launching preparation work.
    p1 = torch.empty((total, h), device=x.device, dtype=torch.int8)
    p2 = torch.empty((total, i), device=x.device, dtype=torch.int8)
    ps = torch.empty((total, 1), device=x.device, dtype=torch.float32)
    bm1 = op1.get_blocksize_m(p1, b1, up, ps, s1, n_group=e)
    bm2 = op2.get_blocksize_m(p2, b2, down, ps, s2, n_group=e)
    if any(b not in (8, 16, 32, 64, 128, 256, 512) for b in (bm1, bm2)):
        raise NotImplementedError("no native grouped kernel supports these dimensions")
    del p1, p2, ps
    prefix = [0]
    for c in counts:
        prefix.append(prefix[-1] + c)
    seg = torch.tensor(prefix, device=x.device, dtype=torch.int32)
    tiles1 = torch.empty(e + 1, device=x.device, dtype=torch.int32)
    tiles2 = tiles1 if bm1 == bm2 else torch.empty_like(tiles1)
    routes = torch.empty(total, device=x.device, dtype=torch.int32)
    inverse = torch.empty(m * k, device=x.device, dtype=torch.int32)
    counters = torch.zeros(e, device=x.device, dtype=torch.int32)
    # One metadata pass replaces sort + index arithmetic. Atomics are not
    # autotuned because candidates would mutate counters; this mirrors the
    # fixed-launch local-ID metadata path of the existing W4A8 operator.
    _assign_routes[(triton.cdiv(m * k, 256),)](
        topk_ids,
        seg,
        counters,
        routes,
        inverse,
        m * k,
        total,
        E=e,
        BLOCK=256,
        num_warps=4,
    )
    if input_scale is None:
        qa, sa, _ = fgv.scaled_int8_quant(x, None, None, True)
    else:
        qa, sa = x, input_scale
    a1 = torch.empty((total, h), device=x.device, dtype=torch.int8)
    a1_scale = torch.empty((total, 1), device=x.device, dtype=torch.float32)
    bucket = min(triton.next_power_of_2(total), 2048)
    _pack_rows[lambda meta: (total, triton.cdiv(h, meta["BLOCK_H"]))](
        qa, sa, routes, a1, a1_scale, H=h, K=k, ROWS_BUCKET=bucket
    )
    op1.compute_m_num_tiles_indptr(a1, b1, up, seg, tiles1, bm1, n_group=e)
    op1(
        [total, twice_i, h],
        a1,
        b1,
        up,
        a1_scale,
        s1,
        None,
        seg,
        weight_indices,
        tiles1,
        n_group=e,
    )
    from flaggems_vllm.runtime.backend._metax.fused.silu_clamp_quant import (
        can_use,
        silu_clamp_quant,
    )

    gate, value = up[:, :i], up[:, i:]
    if can_use(gate, value):
        a2, a2_scale = silu_clamp_quant(gate, value, clamp_limit)
    else:
        activated = fgv.silu_and_mul_with_clamp(gate, value, clamp_limit)
        a2, a2_scale, _ = fgv.scaled_int8_quant(activated, None, None, True)
    weighted_scale = torch.empty_like(a2_scale)
    _fold_scales[(triton.cdiv(total, 256),)](
        a2_scale, topk_weights, routes, weighted_scale, total, BLOCK=256, num_warps=4
    )
    if bm1 != bm2:
        op2.compute_m_num_tiles_indptr(a2, b2, down, seg, tiles2, bm2, n_group=e)
    op2(
        [total, h, i],
        a2,
        b2,
        down,
        weighted_scale,
        s2,
        None,
        seg,
        weight_indices,
        tiles2,
        n_group=e,
    )
    # Preserve the existing FP32 route-slot reduction and its ordering.
    _reduce_routes[lambda meta: (m, triton.cdiv(h, meta["BLOCK_H"]))](
        down,
        inverse,
        output,
        H=h,
        K=k,
        ROWS_BUCKET=min(triton.next_power_of_2(m), 2048),
    )
    return output
