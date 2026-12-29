# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check ring carry and one-to-one history using independent RMS references."""

import pytest
import torch

import flaggems_vllm as fgv


@pytest.mark.deepseek_v41_compress_norm
@pytest.mark.parametrize("ratio", [1, 2])
def test_completed_groups_and_ring_carry(ratio):
    device = fgv.device
    raw = torch.zeros((3, 512 * ratio), device=device)
    raw[:, :512] = torch.tensor([1.0, 2.0, -2.0], device=device)[:, None]
    weight = torch.ones(512, dtype=torch.bfloat16, device=device)
    pos = torch.arange(1, 4, dtype=torch.int32, device=device)
    state, start, req = None, None, None
    if ratio == 2:
        state = torch.zeros((1, 4, 1024), device=device)
        state[0, 0, :512] = -3
        start = torch.tensor([0, 3], dtype=torch.int32, device=device)
        req = torch.zeros(3, dtype=torch.int32, device=device)
    expected = torch.tensor([-1.0, 37.0, 0.0] if ratio == 2 else [1.0, 1.0, -1.0])
    output = torch.full((3, 512), 37.0, device=device, dtype=torch.bfloat16)
    actual = fgv.deepseek_v41_compress_norm(
        raw, pos, state, pos.clone(), start, req, weight, 1e-6, ratio, output
    )
    assert actual is output
    assert torch.equal(actual.cpu().float(), expected[:, None].expand(-1, 512))
    if state is not None:
        assert torch.equal(state[0, 1:], raw)
        assert bool((state[0, 0, :512] == -3).all())
