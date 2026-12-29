# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify stable logical positions, causal masks and changing graph inputs."""

import pytest
import torch

import flaggems_vllm as fgv


@pytest.mark.deepseek_v41_apply_candidate_mask
def test_candidates_mask_does_not_cross_request_bounds():
    scores = torch.ones((2, 35), device=fgv.device)[:, :27]
    starts = torch.tensor([1, 0], dtype=torch.int32, device=scores.device)
    ends = torch.tensor([18, 26], dtype=torch.int32, device=scores.device)
    blocks = torch.tensor(
        [[1, 1, -1], [0, 3, -1]], device=scores.device, dtype=torch.int32
    )
    out = fgv.deepseek_v41_apply_candidate_mask(scores, starts, ends, blocks, 8)
    expected = torch.full((2, 27), -torch.inf)
    expected[0, 9:17] = 1
    expected[1, :8] = 1
    expected[1, 24:26] = 1
    assert out is scores and torch.equal(out.cpu(), expected)


@pytest.mark.skipif(fgv.vendor_name != "metax", reason="C550 index selection")
@pytest.mark.parametrize("short", [True, False])
def test_stable_k512_replay(short):
    fn = fgv.v41_original_persistent_topk if short else fgv.persistent_topk
    scores = torch.zeros((3, 4099), dtype=torch.float32, device=fgv.device)
    lengths = torch.tensor([0, 57, 4099], dtype=torch.int32, device=scores.device)
    out = torch.empty((3, 512), dtype=torch.int32, device=scores.device)
    scratch = torch.empty(1, dtype=torch.uint8, device=scores.device)
    fn(scores, lengths, out, scratch, stable=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(scores, lengths, out, scratch, stable=True)
    for col in (2048, 4098):
        scores.zero_()
        scores[2, col] = 1.0
        out.fill_(-9)
        graph.replay()
        expected = torch.full((3, 512), -1, dtype=torch.int32)
        expected[1, :57] = torch.arange(57)
        expected[2, :511] = torch.arange(511)
        expected[2, 511] = col
        assert torch.equal(out.cpu(), expected)
