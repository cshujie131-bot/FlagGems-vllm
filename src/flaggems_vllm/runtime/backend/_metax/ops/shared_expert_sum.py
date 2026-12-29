# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""BF16 reduction of eight local shared-expert down projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_partials(
    P0,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    Y,
    OWNER_BASE,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < ELEMENTS
    # In the C550 TP8 layout the 128-Kelement stripe owner contributes last.
    last = ((OWNER_BASE + tl.program_id(0) * BLOCK) // 131072) % 8
    pointers = (P0, P1, P2, P3, P4, P5, P6, P7)
    total = tl.full((BLOCK,), 0, tl.bfloat16)
    deferred = tl.full((BLOCK,), 0, tl.bfloat16)
    for i in tl.static_range(8):
        val = tl.load(pointers[i] + offset, mask, other=0)
        total = (
            total.to(tl.float32) + tl.where(i == last, 0.0, val.to(tl.float32))
        ).to(tl.bfloat16)
        deferred = tl.where(i == last, val, deferred)
    tl.store(
        Y + offset,
        (total.to(tl.float32) + deferred.to(tl.float32)).to(tl.bfloat16),
        mask,
    )


def shared_expert_sum(parts, rank):
    """Return the TP8 BF16 sum for the 1024 rows belonging to this rank.

    Inputs are the eight full-width BF16 partials from the 288-channel
    quantization groups. Neither the input buffers nor their order are changed.
    """
    if type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("shared expert owner must be a TP8 rank")
    if len(parts) != 8:
        raise ValueError("shared expert reduction needs exactly eight partials")
    first = parts[0]
    if any(
        x.shape != (1024, 5120)
        or x.dtype != torch.bfloat16
        or x.device != first.device
        or not x.is_cuda
        or not x.is_contiguous()
        for x in parts
    ):
        raise ValueError(
            "expected eight contiguous BF16 [1024,5120] tensors on one device"
        )
    output = torch.empty_like(first)
    numel = output.numel()
    _sum_partials[(triton.cdiv(numel, 256),)](
        *parts, output, rank * numel, numel, 256, num_warps=4
    )
    return output
