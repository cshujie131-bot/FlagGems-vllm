# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-side lossless preparation for packed inference weight contracts.

These APIs allocate fresh tensors, never requantize, and import no framework
configuration or model classes. Call once during loading, before graph capture.
"""

import torch


def repack_int4_n_to_k(weight):
    """Signed I8 [N/2,K] (low=even N) -> signed INT32 [N,K/8].

    Within each INT32, the lowest nibble is the lowest K index. This is the
    packed contract consumed by the MetaX W4A8 experts operator. CPU only;
    callers shard expert ownership before preparation to avoid duplicate work.
    """
    if weight.device.type != "cpu" or weight.dtype != torch.int8 or weight.ndim != 2:
        raise TypeError("INT4 repack requires a CPU INT8 matrix")
    n2, k = weight.shape
    if n2 <= 0 or k <= 0 or k % 8:
        raise ValueError("packed INT4 requires positive N/2 and K divisible by 8")
    values = weight.to(torch.int64).reshape(n2, k // 8, 8)
    shift = torch.arange(0, 32, 4, dtype=torch.int64)
    output = torch.empty((2 * n2, k // 8), dtype=torch.int32)
    output[0::2] = ((values & 15) << shift).sum(-1).to(torch.int32)
    output[1::2] = (((values >> 4) & 15) << shift).sum(-1).to(torch.int32)
    return output


def e8m0_scale_to_bf16(scale):
    """Decode finite E8M0 scales exactly into fresh CPU BF16 storage.

    Code 255 is NaN and is rejected. Code 0 is 2**-127, not zero. The caller
    owns chunking/lifetime; no entire embedding table is expanded here.
    """
    if scale.device.type != "cpu" or scale.dtype != torch.float8_e8m0fnu:
        raise TypeError("scale conversion requires CPU float8_e8m0fnu storage")
    encoded = scale.view(torch.uint8)
    if torch.any(encoded == 255):
        raise ValueError("nonfinite E8M0 scale in checkpoint")
    bits = encoded.to(torch.int32) << 23
    bits = torch.where(encoded == 0, 1 << 22, bits)
    return bits.contiguous().view(torch.float32).to(torch.bfloat16)
