# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
"""V4.1 n-gram hashes, INT8 table lookup and FP32 Engram gating.

Hash/gate mathematics follows vLLM e77daef89e18 (unchanged at 43067f6df60e).
Request-history construction belongs to the caller. Table storage stays INT8
with one FP32 scale per row, as in the target W8A8 checkpoint.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


def _validate(tensor, shape, dtype, device, name, contiguous=True):
    if tensor.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if tensor.dtype not in dtype:
        raise TypeError(f"{name} has an unsupported dtype")
    if tensor.device != device:
        raise ValueError(f"{name} must share the input device")
    if contiguous and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _require_gpu(tensor):
    if tensor.device.type != "cuda":
        raise NotImplementedError("Engram currently requires CUDA-compatible tensors")


def _hash_size_key(size):
    # Keep the common decode extents exact. Only the tuning cache uses this
    # bucket; the launch grid and token mask still receive the real extent.
    return triton.next_power_of_2(size) if size > 48 else size


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("engram_ngram_hash"),
    key=["N", "LAYERS"],
    strategy=(
        [_hash_size_key, "default"]
        if runtime.device.vendor_name == "metax"
        else "default"
    ),
)
@triton.jit
def _hash_kernel(
    HISTORY,
    MAP,
    MULT,
    PRIME,
    OFFSET,
    OUT,
    N,
    LAYERS: tl.constexpr,
    VOCAB: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    token = (tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    layer = tl.program_id(1)
    head = tl.arange(0, 8)
    valid = token < N
    blocked = tl.full((BLOCK_T,), False, tl.int1)
    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    for shift in tl.static_range(4):
        raw = tl.load(HISTORY + token * 4 + shift, valid, other=-1).to(tl.int64)
        known = valid & (raw >= 0) & (raw < VOCAB)
        compressed = tl.load(MAP + raw, known, other=PAD).to(tl.int64)
        blocked |= ~known
        value = tl.where(blocked, PAD, compressed)
        multiplier = tl.load(MULT + layer * 4 + shift)
        rolling ^= value * multiplier
        if shift > 0:
            column = (shift - 1) * 8 + head
            prime = tl.load(PRIME + layer * 24 + column)
            offset = tl.load(OFFSET + layer * 24 + column)
            hashed = rolling[:, None] % prime[None, :] + offset[None, :]
            address = ((token * LAYERS + layer) * 24)[:, None] + column[None, :]
            tl.store(OUT + address, hashed, valid[:, None])


def engram_ngram_hash(history_ids, token_map, multipliers, primes, offsets, pad_id):
    """Return INT32 [N,L,24] hashes from raw current-to-past history [N,4].

    Negative/out-of-vocabulary raw ids terminate the n-gram: that position
    and all older positions use pad_id. Primes are positive; multipliers
    and compressed ids are nonnegative and their products must fit INT64.
    The caller validates this fixed model layout before device transfer.
    No inputs are modified; no history/cache is retained between calls.
    """
    logger.debug("GEMS ENGRAM_NGRAM_HASH")
    _require_gpu(history_ids)
    if history_ids.ndim != 2 or history_ids.shape[1] != 4:
        raise ValueError("history_ids must be [N,4]")
    n = history_ids.shape[0]
    if token_map.ndim != 1 or token_map.numel() == 0:
        raise ValueError("token_map must be a nonempty vector")
    if multipliers.ndim != 2 or multipliers.shape[1] != 4 or multipliers.shape[0] == 0:
        raise ValueError("multipliers must be [positive layers,4]")
    layers = multipliers.shape[0]
    device = history_ids.device
    for tensor, shape, dtype, name in [
        (history_ids, (n, 4), (torch.int32, torch.int64), "history_ids"),
        (token_map, (token_map.numel(),), (torch.int32,), "token_map"),
        (multipliers, (layers, 4), (torch.int64,), "multipliers"),
        (primes, (layers, 3, 8), (torch.int64,), "primes"),
        (offsets, (layers, 24), (torch.int64,), "offsets"),
    ]:
        _validate(tensor, shape, dtype, device, name)
    if (
        not isinstance(pad_id, int)
        or isinstance(pad_id, bool)
        or not 0 <= pad_id < 2**31
    ):
        raise ValueError("pad_id must be a nonnegative INT32 compressed id")
    with runtime.torch_device_fn.device(device):
        output = torch.empty((n, layers, 24), device=device, dtype=torch.int32)
        if n:
            _hash_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_T"]), layers)](
                history_ids,
                token_map,
                multipliers,
                primes,
                offsets,
                output,
                n,
                layers,
                token_map.numel(),
                pad_id,
            )
    return output


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("engram_embedding_int8"), key=["D", "LOCAL_HEADS"]
)
@triton.jit
def _lookup_kernel(
    W,
    SCALE,
    IDS,
    OUT,
    N,
    ROWS,
    STRIDE_T,
    STRIDE_H,
    D: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    HEAD_START: tl.constexpr,
    VOCAB_START: tl.constexpr,
    SCALE_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    row = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    token = row // LOCAL_HEADS
    head = HEAD_START + row % LOCAL_HEADS
    valid = token < N
    index = tl.load(IDS + token * STRIDE_T + head * STRIDE_H, valid, other=-1).to(
        tl.int64
    )
    owned = valid & (index >= VOCAB_START) & (index < VOCAB_START + ROWS)
    local = tl.where(owned, index - VOCAB_START, 0)
    extent: tl.constexpr = triton.next_power_of_2(D)
    col = tl.arange(0, extent)
    value = tl.load(
        W + local[:, None] * D + col[None, :],
        owned[:, None] & (col[None, :] < D),
        other=0,
    ).to(tl.float32)
    scale = tl.load(
        SCALE + local[:, None] * SCALE_COLS + col[None, :] // (D // SCALE_COLS),
        owned[:, None] & (col[None, :] < D),
        other=0,
    ).to(tl.float32)
    tl.store(
        OUT + row[:, None] * D + col[None, :],
        value * scale,
        valid[:, None] & (col[None, :] < D),
    )


def engram_embedding_int8(
    weight, weight_scale, hash_ids, head_start, local_heads, vocab_start
):
    """Return fresh BF16 [N,local_heads,D] rows from this rank's INT8 table.

    weight is [rows,D], scale FP32 [rows,1], hash_ids INT32/INT64 [N,heads]
    (positive strides permitted). A hash outside this shard writes zero.
    Head indices name consecutive complete buckets; table offsets use
    INT64 even when the local table has more than 2**31 elements.
    No inputs are modified; the caller owns any persistent staging copy.
    """
    logger.debug("GEMS ENGRAM_EMBEDDING_INT8")
    _require_gpu(weight)
    if weight.ndim != 2 or weight.shape[1] <= 0:
        raise ValueError("weight must be [rows,positive head_dim]")
    if hash_ids.ndim != 2:
        raise ValueError("hash_ids must be [N,heads]")
    if any(
        not isinstance(v, int) or isinstance(v, bool)
        for v in (head_start, local_heads, vocab_start)
    ):
        raise TypeError("Engram shard coordinates must be integers")
    if (
        head_start < 0
        or local_heads <= 0
        or head_start + local_heads > hash_ids.shape[1]
        or vocab_start < 0
    ):
        raise ValueError("Invalid Engram head or vocabulary shard")
    rows, dim = weight.shape
    n = hash_ids.shape[0]
    device = weight.device
    _validate(weight, (rows, dim), (torch.int8,), device, "weight")
    if weight_scale.shape == (rows, 1):
        _validate(weight_scale, (rows, 1), (torch.float32,), device, "weight_scale")
    elif dim % 32 == 0 and weight_scale.shape == (rows, dim // 32):
        _validate(
            weight_scale, (rows, dim // 32), (torch.bfloat16,), device, "weight_scale"
        )
    else:
        raise ValueError("Engram supports FP32 row scales or BF16 group32 scales")
    _validate(
        hash_ids, hash_ids.shape, (torch.int32, torch.int64), device, "hash_ids", False
    )
    if any(s <= 0 for s in hash_ids.stride()) and n:
        raise ValueError("hash_ids must have positive strides")
    with runtime.torch_device_fn.device(device):
        output = torch.empty((n, local_heads, dim), device=device, dtype=torch.bfloat16)
        if n:
            _lookup_kernel[
                lambda meta: (triton.cdiv(n * local_heads, meta["BLOCK_R"]),)
            ](
                weight,
                weight_scale,
                hash_ids,
                output,
                n,
                rows,
                *hash_ids.stride(),
                dim,
                local_heads,
                head_start,
                vocab_start,
                weight_scale.shape[1],
            )
    return output


@libentry()
@libtuner(configs=runtime.get_tuned_config("engram_gated_add"), key=["H"])
@triton.jit
def _gate_kernel(
    HIDDEN,
    GATE_INPUT,
    KV,
    QW,
    KW,
    MASK,
    OUT,
    H: tl.constexpr,
    EPS: tl.constexpr,
    MINIMUM: tl.constexpr,
    HAS_MASK: tl.constexpr,
    SEPARATE_GATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // 4
    stream = row % 4
    extent: tl.constexpr = triton.next_power_of_2(H)
    d = tl.arange(0, extent)
    valid = d < H
    hidden = tl.load(HIDDEN + row * H + d, valid, other=0).to(tl.float32)
    query = (
        tl.load(GATE_INPUT + row * H + d, valid, other=0).to(tl.float32)
        if SEPARATE_GATE
        else hidden
    )
    key = tl.load(KV + token * 5 * H + stream * H + d, valid, other=0).to(tl.float32)
    q = tl.load(QW + stream * H + d, valid, other=0).to(tl.float32)
    k = tl.load(KW + stream * H + d, valid, other=0).to(tl.float32)
    hidden_rms = tl.rsqrt(tl.sum(query * query, 0) / H + EPS)
    key_rms = tl.rsqrt(tl.sum(key * key, 0) / H + EPS)
    dot = tl.sum(query * (q * k) * key, 0) * hidden_rms * key_rms * tl.rsqrt(H * 1.0)
    magnitude = tl.sqrt(
        tl.maximum(tl.abs(dot), MINIMUM, propagate_nan=tl.PropagateNan.ALL)
    )
    # Torch sum starts from +0 even for a singleton -0 product; match
    # that reduction boundary before applying the signed square root.
    negative = dot < 0
    gate = tl.sigmoid(tl.where(negative, -magnitude, magnitude))
    if HAS_MASK:
        active = tl.load(MASK + token)
        gate = tl.where(active, gate, 0.0)
    value = tl.load(KV + token * 5 * H + 4 * H + d, valid, other=0).to(tl.float32)
    tl.store(OUT + row * H + d, hidden + gate * value, valid)


def engram_gated_add(
    hidden_states,
    kv,
    q_weight,
    k_weight,
    eps=1e-20,
    clamp_value=1e-6,
    token_mask=None,
    gate_input=None,
    rotation_block=None,
):
    """Return fresh BF16 residuals using per-HC FP32 normalized gate scores.

    hidden=[N,4,H], kv=[N,5H], q/k_weight=[4,H] are contiguous BF16.
    Optional BOOL [N] token_mask zeros the gate; ordinary IEEE nonfinite
    propagation still applies to value multiplication. Scalars are finite,
    eps positive and clamp_value nonnegative. No input/state is modified.
    An optional FP32 square rotation block restores the gate input basis via
    its transpose in FP32. Value and residual remain in their saved basis.
    It is mutually exclusive with an explicit BF16/FP32 gate_input.
    """
    logger.debug("GEMS ENGRAM_GATED_ADD")
    _require_gpu(hidden_states)
    if (
        hidden_states.ndim != 3
        or hidden_states.shape[1] != 4
        or hidden_states.shape[2] <= 0
    ):
        raise ValueError("hidden_states must be [N,4,positive hidden]")
    n, _, hidden = hidden_states.shape
    device = hidden_states.device
    for tensor, shape, name in [
        (hidden_states, (n, 4, hidden), "hidden_states"),
        (kv, (n, 5 * hidden), "kv"),
        (q_weight, (4, hidden), "q_weight"),
        (k_weight, (4, hidden), "k_weight"),
    ]:
        _validate(tensor, shape, (torch.bfloat16,), device, name)
    if token_mask is not None:
        _validate(token_mask, (n,), (torch.bool,), device, "token_mask")
    if gate_input is not None:
        _validate(
            gate_input,
            hidden_states.shape,
            (torch.bfloat16, torch.float32),
            device,
            "gate_input",
        )
    if rotation_block is not None:
        if gate_input is not None:
            raise ValueError("gate_input and rotation_block are mutually exclusive")
        if rotation_block.ndim != 2 or rotation_block.shape[0] <= 0:
            raise ValueError("rotation_block must be a positive square matrix")
        block = rotation_block.shape[0]
        _validate(
            rotation_block, (block, block), (torch.float32,), device, "rotation_block"
        )
        if hidden % block:
            raise ValueError("hidden dimension must be divisible by the rotation block")
        import flag_gems
    for value, name in [(eps, "eps"), (clamp_value, "clamp_value")]:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite real scalar")
    if eps <= 0 or clamp_value < 0:
        raise ValueError("Engram requires positive eps and nonnegative clamp_value")
    with runtime.torch_device_fn.device(device):
        output = torch.empty_like(hidden_states)
        if n:
            if rotation_block is not None:
                value = flag_gems.to_copy(hidden_states, dtype=torch.float32)
                gate_input = flag_gems.mm(
                    value.reshape(-1, block), rotation_block.T.contiguous()
                ).reshape_as(hidden_states)
            _gate_kernel[(n * 4,)](
                hidden_states,
                hidden_states if gate_input is None else gate_input,
                kv,
                q_weight,
                k_weight,
                token_mask if token_mask is not None else hidden_states,
                output,
                hidden,
                eps,
                clamp_value,
                token_mask is not None,
                gate_input is not None,
                enable_fp_fusion=False,
            )
    return output
