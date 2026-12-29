# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable FP32 sqrt-softplus expert selection with text/image routing bias."""
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner


@libentry()
@libtuner(configs=runtime.get_tuned_config("sqrtsoftplus_topk"), key=["E", "TOPK"])
@triton.jit
def _route(
    LOGITS,
    BIAS,
    VL,
    IDS,
    PADDING,
    OUT_WEIGHT,
    OUT_ID,
    SCALE,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    LO: tl.constexpr,
    HAS_IMAGE: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, BLOCK_E)
    value = tl.load(LOGITS + row * E + expert, expert < E, other=0).to(tl.float32)
    # Unlike log(1+exp(x)), log1p retains finite scores at x=-20/-80.
    softplus = tl.maximum(value, 0.0) + libdevice.log1p(tl.exp(-tl.abs(value)))
    scores = tl.sqrt(softplus)
    bias = tl.load(BIAS + expert, expert < E, other=0.0)
    if HAS_IMAGE:
        token = tl.load(IDS + row)
        visual = tl.load(VL + expert, expert < E, other=0.0)
        bias = tl.where((token >= LO) & (token < LO + 5), visual, bias)
    selected = tl.where(expert < E, scores + bias, -float("inf"))
    selected = tl.where(selected == selected, selected, -1e30)
    slots = tl.arange(0, BLOCK_K)
    weights = tl.full((BLOCK_K,), 0.0, tl.float32)
    indices = tl.full((BLOCK_K,), -1, tl.int32)
    for k in tl.static_range(TOPK):
        peak = tl.max(selected, 0)
        index = tl.min(tl.where(selected == peak, expert, E), 0)
        weight = tl.sum(tl.where(expert == index, scores, 0.0), 0)
        weights = tl.where(slots == k, weight, weights)
        indices = tl.where(slots == k, index, indices)
        selected = tl.where(expert == index, -float("inf"), selected)
    if RENORMALIZE:
        total = tl.sum(weights, 0)
        weights *= SCALE / tl.where(total > 0, total, 1.0)
    else:
        weights *= SCALE
    if HAS_PADDING:
        padded = tl.load(PADDING + row)
        weights = tl.where(padded, 0.0, weights)
        indices = tl.where(padded, -1, indices)
    tl.store(OUT_WEIGHT + row * TOPK + slots, weights, slots < TOPK)
    tl.store(OUT_ID + row * TOPK + slots, indices, slots < TOPK)


def sqrtsoftplus_topk(
    logits,
    correction_bias,
    topk,
    *,
    renormalize=True,
    routed_scaling_factor=1.0,
    input_ids=None,
    bias_vl=None,
    image_sentinel_lo=0,
    indices_dtype=torch.int32,
    is_padding=None,
):
    """Fresh FP32 weights and INT32/64 IDs [M,K]; inputs are unchanged.

    Logits are contiguous FP32 [M,E], biases FP32 [E]. Image IDs choose the
    visual bias on [lo,lo+5) when lo>0. Bias affects selection only. Original
    sqrt(softplus(logits)) gives routing weights; a zero sum yields zeros.
    Equal selection scores prefer lower expert IDs. NaN selected weights
    propagate; padding writes weight0 and ID-1. No persistent workspace.
    """
    if (
        logits.ndim != 2
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or logits.device.type != "cuda"
    ):
        raise ValueError("routing logits must be contiguous accelerator FP32 [M,E]")
    m, e = logits.shape
    if e > 512:
        raise NotImplementedError("sqrt-softplus routing supports up to 512 experts")
    if not isinstance(topk, int) or not 0 < topk <= min(e, 32):
        raise ValueError("topk must be positive and <= min(E,32)")
    for bias in [correction_bias] + ([] if bias_vl is None else [bias_vl]):
        if (
            bias.shape != (e,)
            or bias.dtype != torch.float32
            or bias.device != logits.device
            or not bias.is_contiguous()
        ):
            raise ValueError("bias must be contiguous FP32 [E] on the logit device")
    if indices_dtype not in (torch.int32, torch.int64):
        raise TypeError("routing IDs must be INT32/INT64")
    if not math.isfinite(routed_scaling_factor):
        raise ValueError("routing scale must be finite")
    has_image = bias_vl is not None and image_sentinel_lo > 0
    if has_image and (
        input_ids is None
        or input_ids.shape != (m,)
        or input_ids.dtype not in (torch.int32, torch.int64)
        or input_ids.device != logits.device
        or not input_ids.is_contiguous()
    ):
        raise ValueError("image routing requires contiguous integer IDs per row")
    if is_padding is not None and (
        is_padding.shape != (m,)
        or is_padding.dtype != torch.bool
        or is_padding.device != logits.device
        or not is_padding.is_contiguous()
    ):
        raise ValueError("padding must be a contiguous BOOL vector matching rows")
    weight = torch.empty((m, topk), dtype=torch.float32, device=logits.device)
    ids = torch.empty((m, topk), dtype=indices_dtype, device=logits.device)
    if m:
        _route[(m,)](
            logits,
            correction_bias,
            bias_vl,
            input_ids,
            is_padding,
            weight,
            ids,
            routed_scaling_factor,
            e,
            topk,
            image_sentinel_lo,
            has_image,
            is_padding is not None,
            renormalize,
            BLOCK_E=triton.next_power_of_2(e),
            BLOCK_K=triton.next_power_of_2(topk),
        )
    return weight, ids
