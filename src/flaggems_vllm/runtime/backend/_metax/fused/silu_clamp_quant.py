# SPDX-License-Identifier: Apache-2.0
"""C550 W4A8 activation/quantization fusion with materialized-BF16 rounding.

The public expert operators retain their existing interface and other paths.
Only the measured2304-column C550 inference domain uses this fixed launch;
no NVIDIA kernel/autotuning configuration is changed.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.scaled_int8_quant import _round_i8_sat
from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    _normalize_limit,
    _silu_clamp_value,
)


def can_use(gate, up):
    return (
        gate.ndim == up.ndim == 2
        and gate.shape == up.shape
        and gate.shape[0] >= 48
        and gate.shape[1] == 2304
        and gate.dtype == up.dtype == torch.bfloat16
        and gate.device == up.device
        and gate.device.type == "cuda"
        and gate.stride(1) == up.stride(1) == 1
        and not (gate.requires_grad or up.requires_grad)
        and torch.cuda.get_device_name(gate.device).replace(" ", "_") == "MetaX_C550"
    )


@triton.jit
def _silu_clamp_quant(
    G,
    U,
    Q,
    S,
    IDS,
    COLS: tl.constexpr,
    GS: tl.constexpr,
    US: tl.constexpr,
    LIMIT: tl.constexpr,
    MAIN: tl.constexpr,
    TAIL: tl.constexpr,
    TB: tl.constexpr,
    FILTER: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if FILTER:
        if tl.load(IDS + row) < 0:
            return
    col = tl.arange(0, MAIN)
    gate = tl.load(G + row * GS + col).to(tl.float32)
    up = tl.load(U + row * US + col).to(tl.float32)
    # This round is observable through the INT8 values and the FP32 scale;
    # match the old separate activation store before taking the row absmax.
    value = _silu_clamp_value(gate, up, LIMIT).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.abs(value), 0)
    if TAIL:
        t = tl.arange(0, TB)
        tail_g = tl.load(G + row * GS + MAIN + t, t < TAIL, 0).to(tl.float32)
        tail_u = tl.load(U + row * US + MAIN + t, t < TAIL, 0).to(tl.float32)
        tail = _silu_clamp_value(tail_g, tail_u, LIMIT).to(tl.bfloat16).to(tl.float32)
        tail = tl.where(t < TAIL, tail, 0.0)
        maximum = tl.maximum(maximum, tl.max(tl.abs(tail), 0))
    scale = maximum / 127.0
    inverse = tl.where(maximum == 0.0, 0.0, 127.0 / maximum)
    tl.store(S + row, scale)
    tl.store(Q + row * COLS + col, _round_i8_sat(value * inverse))
    if TAIL:
        tl.store(Q + row * COLS + MAIN + t, _round_i8_sat(tail * inverse), t < TAIL)


def silu_clamp_quant(gate, up, limit, *, local_ids=None):
    """Caller selects the measured domain before this numeric invocation."""
    rows, cols = gate.shape
    output = torch.empty((rows, cols), device=gate.device, dtype=torch.int8)
    scale = torch.empty((rows, 1), device=gate.device, dtype=torch.float32)
    main = triton.next_power_of_2(cols)
    if main != cols:
        main //= 2
    tail = cols - main
    _silu_clamp_quant[(rows,)](
        gate,
        up,
        output,
        scale,
        local_ids,
        cols,
        gate.stride(0),
        up.stride(0),
        _normalize_limit(gate, limit),
        main,
        tail,
        triton.next_power_of_2(max(1, tail)),
        local_ids is not None,
        num_warps=4,
    )
    return output, scale
