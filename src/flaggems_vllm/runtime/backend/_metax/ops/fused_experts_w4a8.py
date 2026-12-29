# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MCTLASS W4A8 experts using existing FGV quantization/activation/reduction.

The native ABI follows MetaX-MACA/vLLM-metax 0962c8735ffe, including packed
INT32 views, per-channel scales and token-alignment contracts. No weight
unpacking or floating-point weight copy is materialized by this wrapper.
"""

import math
from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _gemm():
    from mctlassEx import FusedMoeGEMM

    return FusedMoeGEMM()


@triton.jit
def _local_route_ids(
    ids,
    expert_map,
    local_ids,
    n,
    global_e: tl.constexpr,
    local_e: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(ids + pos, pos < n, other=-1).to(tl.int64)
    valid = (pos < n) & (expert >= 0) & (expert < global_e)
    owned = tl.load(expert_map + expert, valid, other=-1)
    tl.store(
        local_ids + pos, tl.where((owned >= 0) & (owned < local_e), owned, -1), pos < n
    )


@triton.jit
def _sum_owned_routes(
    X, IDS, Y, H: tl.constexpr, K: tl.constexpr, PAIR: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    # Match the existing pairwise (<128 rows) or sequential reduction order.
    for j in tl.static_range(0, K, 2):
        local_a = tl.load(IDS + row * K + j) >= 0
        a = tl.load(X + (row * K + j) * H + col, (col < H) & local_a, 0).to(tl.float32)
        local_b = tl.load(IDS + row * K + j + 1) >= 0
        b = tl.load(X + (row * K + j + 1) * H + col, (col < H) & local_b, 0).to(
            tl.float32
        )
        if PAIR:
            acc += a + b
        else:
            acc += a
            acc += b
    tl.store(Y + row * H + col, acc, col < H)


@triton.jit
def _two_group_partials(
    src, ids, out, H: tl.constexpr, PAIR: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    a = tl.full((BLOCK,), 0.0, tl.float32)
    b = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(0, 6, 2):
        e0 = tl.load(ids + row * 6 + j)
        e1 = tl.load(ids + row * 6 + j + 1)
        x = tl.load(src + (row * 6 + j) * H + col, (col < H) & (e0 >= 0), other=0.0).to(
            tl.float32
        )
        y = tl.load(
            src + (row * 6 + j + 1) * H + col, (col < H) & (e1 >= 0), other=0.0
        ).to(tl.float32)
        xa = tl.where(e0 < 24, x, 0.0)
        ya = tl.where(e1 < 24, y, 0.0)
        xb = tl.where(e0 >= 24, x, 0.0)
        yb = tl.where(e1 >= 24, y, 0.0)
        if PAIR:
            a += xa + ya
            b += xb + yb
        else:
            a += xa
            a += ya
            b += xb
            b += yb
    tl.store(out + (2 * row) * H + col, a, col < H)
    tl.store(out + (2 * row + 1) * H + col, b, col < H)


def fused_experts_w4a8(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    *,
    clamp_limit=10.0,
    global_num_experts=None,
    expert_map=None,
    input_scale=None,
    return_group_partials=False,
):
    from flaggems_vllm import (
        moe_align_block_size,
        moe_sum,
        scaled_int8_quant,
        silu_and_mul_with_clamp,
    )

    if hidden_states.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("expected [M,H] activations and rank-three expert weights")
    m, h = hidden_states.shape
    e, twice_i, packed_h = w1.shape
    i = twice_i // 2
    if e <= 0 or i <= 0 or twice_i != 2 * i or h % 8 or i % 8:
        raise ValueError(
            "W4A8 requires positive experts/intermediate and H/I divisible by eight"
        )
    if packed_h * 8 != h or w2.shape != (e, h, i // 8):
        raise ValueError("packed expert shapes do not match activation dimensions")
    if topk_ids.ndim != 2 or topk_ids.shape[0] != m or topk_ids.shape[1] <= 0:
        raise ValueError("expert IDs must be [M,positive topk]")
    topk = topk_ids.shape[1]
    global_e = e if global_num_experts is None else global_num_experts
    if expert_map is not None:
        if expert_map.dtype not in (torch.int32, torch.int64) or expert_map.shape != (
            global_e,
        ):
            raise ValueError(
                "expert map must cover global experts with integer indices"
            )
        if expert_map.device != hidden_states.device or not expert_map.is_contiguous():
            raise ValueError("expert map must be contiguous on the activation device")
    elif global_e != e:
        raise ValueError("global/local expert counts require an expert map")
    expected = (
        (hidden_states, torch.bfloat16 if input_scale is None else torch.int8),
        (w1, torch.int32),
        (w2, torch.int32),
        (topk_weights, torch.float32),
        (w1_scale, torch.float32),
        (w2_scale, torch.float32),
    )
    tensors = [x for x, _ in expected] + [topk_ids]
    if any(x.dtype != dtype for x, dtype in expected):
        raise TypeError(
            "W4A8 requires BF16 activations, INT32 packed weights and FP32 scales/router weights"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert IDs must be INT32 or INT64")
    if any(x.device != hidden_states.device or not x.is_contiguous() for x in tensors):
        raise ValueError("W4A8 tensors must be contiguous and share one device")
    if hidden_states.device.type != "cuda":
        raise NotImplementedError("W4A8 requires a CUDA-compatible MetaX device")
    if (
        topk_weights.shape != topk_ids.shape
        or w1_scale.shape != (e, 1, 2 * i)
        or w2_scale.shape != (e, 1, h)
    ):
        raise ValueError("router weights or per-channel scale shapes are invalid")
    if not math.isfinite(clamp_limit) or clamp_limit <= 0:
        raise ValueError("SwiGLU clamp limit must be finite and positive")
    if input_scale is not None:
        if (
            input_scale.shape != (m, 1)
            or input_scale.dtype != torch.float32
            or input_scale.device != hidden_states.device
            or not input_scale.is_contiguous()
        ):
            raise ValueError(
                "prequantized activations require contiguous FP32 per-row scales"
            )
    # IDs are validated by the framework router; no device-to-host ID readback.
    if return_group_partials and (
        m not in (32, 40, 48, 56, 64)
        or (e, global_e, topk, h, i) != (48, 384, 6, 5120, 2304)
        or expert_map is None
    ):
        raise ValueError(
            "group partials require the C550 mirrored 32/40/48/56/64-row decode layout"
        )
    output = torch.empty(
        (m, 2, h) if return_group_partials else (m, h),
        device=hidden_states.device,
        dtype=torch.bfloat16,
    )
    if not m:
        return output

    native = _gemm()
    skip_unowned = (
        expert_map is not None
        and global_e > e
        and m in (64, 128)
        and (topk, h, i) == (6, 5120, 2304)
        and torch.cuda.get_device_name(hidden_states.device).replace(" ", "_")
        == "MetaX_C550"
    )
    skip_unowned = skip_unowned or return_group_partials
    allocate = torch.empty if skip_unowned else torch.zeros
    up = allocate((m, topk, 2 * i), dtype=torch.bfloat16, device=hidden_states.device)
    down = allocate((m * topk, 1, h), dtype=torch.bfloat16, device=hidden_states.device)
    probe1 = torch.empty((m, h), dtype=torch.int8, device=hidden_states.device)
    probe2 = torch.empty((m * topk, i), dtype=torch.int8, device=hidden_states.device)
    b1, b2 = w1.view(torch.quint4x2), w2.view(torch.quint4x2)
    # Choose both native implementations before numerical execution begins.
    block1 = native.get_kernel_m(probe1, b1, up, e, m, 2 * i, h, topk)
    block2 = native.get_kernel_m(probe2, b2, down, e, m * topk, h, i, 1)
    if block1 <= 0 or block2 <= 0:
        raise NotImplementedError("no MCTLASS W4A8 kernel supports these shapes")
    del probe1, probe2
    # Align in the local expert domain. Route positions still index the original
    # input rows and weights; aliased global IDs accumulate into the same expert.
    local_ids = topk_ids
    if expert_map is not None:
        local_ids = torch.empty_like(topk_ids, dtype=torch.int32)
        _local_route_ids[(triton.cdiv(topk_ids.numel(), 256),)](
            topk_ids,
            expert_map,
            local_ids,
            topk_ids.numel(),
            global_e,
            e,
            BLOCK=256,
            num_warps=4,
        )
    first = moe_align_block_size(local_ids, block1, e)
    second = first if block1 == block2 else moe_align_block_size(local_ids, block2, e)
    if input_scale is None:
        a1, s1, _ = scaled_int8_quant(hidden_states, None, None, True)
    else:
        a1, s1 = hidden_states, input_scale
    native(
        m,
        2 * i,
        h,
        e,
        first[0].numel(),
        topk,
        a1,
        b1,
        up,
        s1,
        w1_scale,
        None,
        topk_weights,
        *first,
        False,
        filter_expert=True,
    )
    gate_up = up.view(m * topk, 2 * i)
    from flaggems_vllm.runtime.backend._metax.fused.silu_clamp_quant import (
        can_use,
        silu_clamp_quant,
    )

    gate, value = gate_up[:, :i], gate_up[:, i:]
    if can_use(gate, value):
        a2, s2 = silu_clamp_quant(
            gate,
            value,
            clamp_limit,
            local_ids=local_ids if skip_unowned else None,
        )
    else:
        activated = silu_and_mul_with_clamp(gate, value, clamp_limit)
        a2, s2, _ = scaled_int8_quant(activated, None, None, True)
    native(
        m * topk,
        h,
        i,
        e,
        second[0].numel(),
        1,
        a2,
        b2,
        down,
        s2,
        w2_scale,
        None,
        topk_weights,
        *second,
        True,
        filter_expert=True,
    )
    if return_group_partials:
        # The reference sees both DPs' rows in a single routed MoE invocation.
        _two_group_partials[(m, triton.cdiv(h, 256))](
            down, local_ids, output, h, 2 * m < 128, 256, num_warps=4
        )
    elif skip_unowned:
        _sum_owned_routes[(m, triton.cdiv(h, 256))](
            down,
            local_ids,
            output,
            h,
            topk,
            m < 128,
            256,
            num_warps=4,
        )
    else:
        moe_sum(down.view(m, topk, h), output)
    return output
