# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check packed INT4 orientation and E8M0 exponents with CPU scalars."""

import pytest
import torch

from flaggems_vllm.ops.quantized_weight_formats import (
    e8m0_scale_to_bf16,
    repack_int4_n_to_k,
)


@pytest.mark.repack_int4_n_to_k
def test_repack_rows_and_columns():
    packed = torch.arange(-128, 128, dtype=torch.int8).reshape(8, 32)
    result = repack_int4_n_to_k(packed)
    assert result.shape == (16, 4) and result.dtype == torch.int32
    for i, row in enumerate(result.tolist()):
        for j, word in enumerate(row):
            for nibble in range(8):
                src = int(packed[i // 2, j * 8 + nibble])
                assert (word >> (4 * nibble)) & 15 == (src >> (4 * (i % 2))) & 15
    with pytest.raises(ValueError, match="divisible"):
        repack_int4_n_to_k(packed[:, :17])


@pytest.mark.e8m0_scale_to_bf16
def test_finite_exponents_and_nan():
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    result = e8m0_scale_to_bf16(codes[:-1])
    assert result.dtype == torch.bfloat16
    assert result.tolist() == [2.0 ** (i - 127) for i in range(255)]
    with pytest.raises(ValueError, match="nonfinite"):
        e8m0_scale_to_bf16(codes)
