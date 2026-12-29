# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed symmetric INT4 experts with dynamic per-token INT8 activations."""

from flaggems_vllm import runtime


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
    """Return fresh BF16 [M,H] routed output; all input tensors are unchanged.

    Packed weights are INT32 [E,2I,H/8] and [E,H,I/8] in MACA nibble order.
    FP32 scales are [E,1,2I] and [E,1,H]. Activations are BF16, or INT8 with
    contiguous FP32 [M,1] input_scale supplied by the caller. Router weights
    are FP32 and IDs INT32/64 [M,topk]. Shared experts/TP reduction are owned
    by the framework. Only the MetaX native MCTLASS path is supported.
    """
    if runtime.device.vendor_name != "metax":
        raise NotImplementedError("packed W4A8 experts require MetaX MCTLASS")
    from flaggems_vllm.runtime.backend._metax.ops.fused_experts_w4a8 import (
        fused_experts_w4a8 as implementation,
    )

    return implementation(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        clamp_limit=clamp_limit,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        input_scale=input_scale,
        return_group_partials=return_group_partials,
    )
