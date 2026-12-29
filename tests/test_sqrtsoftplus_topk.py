# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check visual bias, ties and masked rows with independent host reference."""

import pytest
import torch

import flaggems_vllm as fgv


@pytest.mark.sqrtsoftplus_topk
def test_visual_bias_only_changes_selection():
    logits = torch.zeros((4, 384), dtype=torch.float32, device=fgv.device)
    logits[:, 0] = 2.0
    bias = torch.zeros(384, device=fgv.device)
    visual = bias.clone()
    visual[-1] = 3.0
    ids = torch.tensor([99, 100, 105, 104], device=fgv.device)
    pad = torch.tensor([False, False, False, True], device=fgv.device)
    weight, expert = fgv.sqrtsoftplus_topk(
        logits,
        bias,
        6,
        input_ids=ids,
        bias_vl=visual,
        image_sentinel_lo=100,
        is_padding=pad,
        routed_scaling_factor=1.5,
    )
    score = torch.nn.functional.softplus(logits.cpu().double()).sqrt()
    target = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [383, 0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4, 5],
        ]
    )
    ref = torch.gather(score[:3], 1, target)
    ref *= 1.5 / ref.sum(dim=1, keepdim=True)
    torch.testing.assert_close(weight[:3].cpu(), ref.float(), atol=1e-6, rtol=1e-5)
    assert torch.equal(expert[:3].cpu(), target.int())
    assert (weight[3] == 0).all() and (expert[3] == -1).all()
