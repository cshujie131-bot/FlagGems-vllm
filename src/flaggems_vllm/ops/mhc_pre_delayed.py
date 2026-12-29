# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 delayed mHC, aligned with vLLM e77daef89e18.

The projection stays FP32. The previous sublayer's pre-mix collapses the
residual, with a BF16 materialization boundary before optional RMSNorm.
"""

import logging

import flag_gems
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flaggems_vllm import runtime
from flaggems_vllm.ops.data_movement import contiguous_copy
from flaggems_vllm.ops.mhc_with_norm import mhc_rms_norm
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


# The MetaX split projection follows the staged design in FGV PR #1143.
# Delayed mHC retains FP32 weights and uses the previous sublayer's pre_mix.
@triton.jit
def _split_projection(
    X,
    FN,
    PARTIAL,
    N,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    BK: tl.constexpr,
    PRECISION: tl.constexpr = "ieee",
):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    split = tl.program_id(1)
    cols = tl.arange(0, 32)
    k = split * CHUNK + tl.arange(0, BK)
    acc = tl.full((16, 32), 0, tl.float32)
    for _ in range(CHUNK // BK):
        x = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < N, other=0).to(
            tl.float32
        )
        w = tl.load(FN + cols[:, None] * K + k[None, :], cols[:, None] < 24, other=0)
        acc = tl.dot(x, tl.trans(w), acc, input_precision=PRECISION)
        k += BK
    dest = (rows[:, None] * (K // CHUNK) + split) * 24 + cols[None, :]
    tl.store(PARTIAL + dest, acc, (rows[:, None] < N) & (cols[None, :] < 24))


@triton.jit
def _reduce_projection(PARTIAL, MIX, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    split = tl.arange(0, triton.next_power_of_2(SPLITS))
    col = tl.arange(0, 32)
    partial = tl.load(
        PARTIAL + (row * SPLITS + split[:, None]) * 24 + col[None, :],
        (split[:, None] < SPLITS) & (col[None, :] < 24),
        other=0.0,
    )
    tl.store(MIX + row * 24 + col, tl.sum(partial, 0), col < 24)


def _metax_split_mixes(x, fn, precision="ieee"):
    n, k = x.shape
    chunk = 1024
    splits = k // chunk
    partial = torch.empty((n, splits, 24), dtype=torch.float32, device=x.device)
    mixes = torch.empty((n, 24), dtype=torch.float32, device=x.device)
    _split_projection[(triton.cdiv(n, 16), splits)](
        x,
        fn,
        partial,
        n,
        k,
        chunk,
        128,
        precision,
        num_warps=4,
        num_stages=1,
    )
    _reduce_projection[(n,)](partial, mixes, splits, num_warps=4)
    return mixes


@libentry()
@libtuner(configs=runtime.get_tuned_config("mhc_pre_delayed_coeff"), key=["K"])
@triton.jit
def _coeff_kernel(
    X,
    MIX,
    SCALE,
    BASE,
    POST,
    COMB,
    NEXT,
    K: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
    REPEATS: tl.constexpr,
):
    row = tl.program_id(0)
    extent: tl.constexpr = triton.next_power_of_2(K)
    k = tl.arange(0, extent)
    x = tl.load(X + row * K + k, k < K, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / K + RMS_EPS)
    h = tl.arange(0, 4)
    pre = tl.load(MIX + row * 24 + h) * inv * tl.load(SCALE) + tl.load(BASE + h)
    post = tl.load(MIX + row * 24 + 4 + h) * inv * tl.load(SCALE + 1) + tl.load(
        BASE + 4 + h
    )
    tl.store(NEXT + row * 4 + h, tl.sigmoid(pre) + PRE_EPS)
    tl.store(POST + row * 4 + h, tl.sigmoid(post) * POST_MULT)
    r = h[:, None]
    c = h[None, :]
    idx = 8 + r * 4 + c
    comb = tl.load(MIX + row * 24 + idx) * inv * tl.load(SCALE + 2) + tl.load(
        BASE + idx
    )
    comb = tl.exp(comb - tl.max(comb, 1)[:, None])
    comb = comb / tl.sum(comb, 1)[:, None] + SINK_EPS
    comb = comb / (tl.sum(comb, 0)[None, :] + SINK_EPS)
    for _ in range(REPEATS - 1):
        comb = comb / (tl.sum(comb, 1)[:, None] + SINK_EPS)
        comb = comb / (tl.sum(comb, 0)[None, :] + SINK_EPS)
    tl.store(COMB + row * 16 + r * 4 + c, comb)


@libentry()
@libtuner(configs=runtime.get_tuned_config("mhc_pre_delayed_collapse"), key=["H"])
@triton.jit
def _collapse_kernel(
    R,
    PRE,
    OUT,
    H: tl.constexpr,
    HAS_PRE: tl.constexpr,
    BLOCK: tl.constexpr,
    METAX_RN: tl.constexpr = False,
):
    row = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = d < H
    a = tl.load(R + row * 4 * H + d, mask, other=0).to(tl.float32)
    b = tl.load(R + row * 4 * H + H + d, mask, other=0).to(tl.float32)
    c = tl.load(R + row * 4 * H + 2 * H + d, mask, other=0).to(tl.float32)
    e = tl.load(R + row * 4 * H + 3 * H + d, mask, other=0).to(tl.float32)
    if HAS_PRE:
        p0 = tl.load(PRE + row * 4)
        p1 = tl.load(PRE + row * 4 + 1)
        p2 = tl.load(PRE + row * 4 + 2)
        p3 = tl.load(PRE + row * 4 + 3)
    else:
        p0, p1, p2, p3 = 1.0, 0.0, 0.0, 0.0
    if METAX_RN:
        # The current MetaX compilation path contracts ordinary mul/add even
        # with enable_fp_fusion=False. RN intrinsics preserve each FP32 step.
        value = libdevice.add_rn(libdevice.mul_rn(a, p0), libdevice.mul_rn(b, p1))
        value = libdevice.add_rn(value, libdevice.mul_rn(c, p2))
        value = libdevice.add_rn(value, libdevice.mul_rn(e, p3))
    else:
        value = ((a * p0 + b * p1) + c * p2) + e * p3
    tl.store(OUT + row * H + d, value, mask)


def mhc_pre_delayed(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix=None,
    x=None,
    norm_weight=None,
    norm_eps=1e-6,
    projection_precision="ieee",
):
    """Return post, residual mix, BF16 layer input and next FP32 pre-mix.

    This forward-only API supports four BF16 residual streams. It does not
    mutate inputs or retain workspace. Caller-owned input lifetimes and stream
    dependencies must extend through consumption of all returned tensors.
    """
    logger.debug("GEMS MHC_PRE_DELAYED")
    if residual.ndim != 3 or residual.dtype != torch.bfloat16:
        raise ValueError("residual must be BF16 [tokens, 4, hidden]")
    n, hc, hidden = residual.shape
    if hc != 4 or residual.device.type != "cuda":
        raise NotImplementedError("delayed mHC requires four streams on a GPU")
    if hidden <= 0 or not residual.is_contiguous():
        raise ValueError("residual must be contiguous with positive hidden size")
    if not isinstance(sinkhorn_repeat, int) or sinkhorn_repeat < 1:
        raise ValueError("sinkhorn_repeat must be a positive integer")
    if x is None:
        x = residual.view(n, hc * hidden)
    if x.ndim != 2 or x.shape[0] != n or x.shape[1] <= 0:
        raise ValueError("x must have shape [tokens, positive input_size]")
    k = x.shape[1]
    if projection_precision not in ("ieee", "tf32"):
        raise ValueError("projection_precision must be ieee or tf32")
    if projection_precision == "tf32" and not (
        runtime.device.vendor_name == "metax"
        and k == 20480
        and torch.cuda.get_device_name(residual.device).replace(" ", "_")
        == "MetaX_C550"
    ):
        raise NotImplementedError(
            "TF32 delayed projection is qualified for C550 K20480"
        )
    tensors = [
        (x, (n, k), torch.bfloat16, "x"),
        (fn, (24, k), torch.float32, "fn"),
        (hc_scale, (3,), torch.float32, "hc_scale"),
        (hc_base, (24,), torch.float32, "hc_base"),
    ]
    if pre_mix is not None:
        tensors.append((pre_mix, (n, 4), torch.float32, "pre_mix"))
    if norm_weight is not None:
        tensors.append((norm_weight, (hidden,), torch.bfloat16, "norm_weight"))
    for tensor, shape, dtype, name in tensors:
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != residual.device
        ):
            raise ValueError(f"{name} shape, dtype or device mismatch")
    for tensor, name in [(x, "x"), (pre_mix, "pre_mix"), (norm_weight, "norm_weight")]:
        if tensor is not None and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    with runtime.torch_device_fn.device(residual.device):
        post = torch.empty((n, 4, 1), device=residual.device, dtype=torch.float32)
        comb = torch.empty((n, 4, 4), device=residual.device, dtype=torch.float32)
        next_pre = torch.empty((n, 4), device=residual.device, dtype=torch.float32)
        value = torch.empty((n, hidden), device=residual.device, dtype=torch.bfloat16)
        if n == 0:
            return post, comb, value, next_pre
        fn = contiguous_copy(fn)
        if runtime.device.vendor_name == "metax" and k == 20480:
            mixes = _metax_split_mixes(x, fn, projection_precision)
        elif runtime.device.vendor_name == "metax":
            projection_input = contiguous_copy(x, torch.float32)
            from flaggems_vllm import triton_scaled_mm

            # Unordered FP32 split-K atomics change mHC coefficients between
            # identical requests. Fixed tiles and IEEE operands also preserve
            # each row's reduction order across prefill/decode batch sizes.
            unit = torch.ones((1,), device=residual.device, dtype=torch.float32)
            mixes = triton_scaled_mm(
                projection_input,
                fn.transpose(0, 1),
                unit,
                unit,
                out_dtype=torch.float32,
                block_size_m=16,
                block_size_n=32,
                block_size_k=128,
                use_heuristic=False,
                input_precision="ieee",
            )
        else:
            mixes = flag_gems.mm(contiguous_copy(x, torch.float32), fn.transpose(0, 1))
        scales, base = map(contiguous_copy, (hc_scale, hc_base))
        _coeff_kernel[(n,)](
            x,
            mixes,
            scales,
            base,
            post,
            comb,
            next_pre,
            k,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            enable_fp_fusion=False,
        )
        _collapse_kernel[lambda meta: (n, triton.cdiv(hidden, meta["BLOCK"]))](
            residual,
            pre_mix if pre_mix is not None else next_pre,
            value,
            hidden,
            pre_mix is not None,
            METAX_RN=runtime.device.vendor_name == "metax",
            enable_fp_fusion=False,
        )
        value = mhc_rms_norm(value, norm_weight, norm_eps)
    return post, comb, value, next_pre


def mhc_collapse(residual, pre_mix=None):
    """Return fresh BF16 [N,H] from four BF16 streams and FP32 [N,4] mix.

    Both inputs are contiguous and share one CUDA-compatible device; H is
    positive and N may be zero. None uses coefficients (1,0,0,0), preserving
    ordinary IEEE multiplication/addition even for nonfinite residuals.
    Four products accumulate sequentially in FP32 before BF16 output. No
    inputs are modified; no buffers, streams or cross-call state are retained.
    """
    logger.debug("GEMS MHC_COLLAPSE")
    if residual.ndim != 3 or residual.dtype != torch.bfloat16:
        raise ValueError("residual must be BF16 [tokens,4,hidden]")
    n, hc, hidden = residual.shape
    if hc != 4 or hidden <= 0 or not residual.is_contiguous():
        raise ValueError("residual must be contiguous [tokens,4,positive hidden]")
    if residual.device.type != "cuda":
        raise NotImplementedError("mHC collapse requires a CUDA-compatible device")
    if pre_mix is not None and (
        pre_mix.shape != (n, 4)
        or pre_mix.dtype != torch.float32
        or pre_mix.device != residual.device
        or not pre_mix.is_contiguous()
    ):
        raise ValueError(
            "pre_mix must be contiguous FP32 [tokens,4] on the same device"
        )
    with runtime.torch_device_fn.device(residual.device):
        output = torch.empty((n, hidden), device=residual.device, dtype=torch.bfloat16)
        if n:
            _collapse_kernel[lambda meta: (n, triton.cdiv(hidden, meta["BLOCK"]))](
                residual,
                pre_mix if pre_mix is not None else residual,
                output,
                hidden,
                pre_mix is not None,
                METAX_RN=runtime.device.vendor_name == "metax",
                enable_fp_fusion=False,
            )
    return output
