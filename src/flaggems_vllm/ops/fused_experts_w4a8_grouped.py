# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Eager grouped W4A8 experts with caller-supplied local route counts."""
from flaggems_vllm import runtime


def fused_experts_w4a8_grouped(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    tokens_per_expert,
    *,
    clamp_limit=10.0,
    input_scale=None,
    fp32_output=False,
):
    """Return [M,H] output for local IDs and authoritative CPU counts.

    IDs are [M,K], local expert indices or -1. Counts contain one integer per
    local expert and must match the IDs (e.g. DeepEP expert_alignment=1).
    Weights remain packed INT32. Supply BF16 activations, or INT8 activations
    with contiguous FP32 [M,1] scales computed per token on the sender.
    The default result is BF16. fp32_output keeps the local route sum in FP32.
    CPU counts make this an eager-only path; no GPU-to-CPU reads are added.
    """
    if runtime.device.vendor_name != "metax":
        raise NotImplementedError("grouped W4A8 experts require MetaX MCTLASS")
    from flaggems_vllm.runtime.backend._metax.ops.fused_experts_w4a8_grouped import (
        fused_experts_w4a8_grouped as implementation,
    )

    return implementation(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        tokens_per_expert,
        clamp_limit=clamp_limit,
        input_scale=input_scale,
        fp32_output=fp32_output,
    )
