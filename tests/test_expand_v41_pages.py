# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent byte-layout reference for the FP8/BF16 page reader."""

import pytest
import torch

import flaggems_vllm as fgv


@pytest.mark.parametrize("rows", [32, 64])
@pytest.mark.expand_v41_pages
def test_active_pages(rows):
    # Two storage pages and a pitch gap. The logical pages arrive out of order.
    device = "cuda"
    storage = torch.zeros(2, rows * 584 + 128, device=device, dtype=torch.uint8)
    cache = storage[:, : rows * 584].view(2, rows, 1, 584)
    data = storage[:, : rows * 576].view(2, rows, 576)
    data[0, :, :448] = 0x38
    data[1, :, :448] = 0x40
    data[:, :, 448:].view(torch.bfloat16).fill_(-3)
    scales = storage[:, rows * 576 : rows * 584].view(2, rows, 8)
    scales.fill_(128)
    table = torch.tensor([[1, 0, -1]], device=device, dtype=torch.int32)
    lengths = torch.tensor([65], device=device, dtype=torch.int32)
    out = torch.full((rows * 3 + 2, 1, 512), -7, device=device, dtype=torch.bfloat16)
    result = fgv.expand_v41_pages(cache, table, lengths, out, 3, 1)
    reference = torch.zeros_like(out)
    reference[0] = reference[-1] = -7
    reference[1 : rows + 1, :, :448] = 4
    reference[rows + 1, :, :448] = 2
    reference[1 : rows + 2, :, 448:] = -3
    assert result is out
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    with pytest.raises(ValueError):
        fgv.expand_v41_pages(cache, table, lengths, out, 3, 3)
