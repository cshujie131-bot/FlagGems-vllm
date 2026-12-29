# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_vllm as fgv

pytestmark = pytest.mark.skipif(
    getattr(fgv, "vendor_name", "") != "metax", reason="MetaX TP8 reduction"
)


def _reference(parts, rank):
    # Independent host calculation. Round every addition as the BF16
    # collective does, including the deferred contribution at each stripe.
    chunks = [x.cpu().view(-1, 131072) for x in parts]
    n = len(chunks[0])
    result = torch.zeros_like(chunks[0])
    for i in range(n):
        last = (rank * n + i) % 8
        order = [j for j in range(8) if j != last] + [last]
        for j in order:
            result[i] = result[i].double() + chunks[j][i].double()
    return result.reshape_as(parts[0])


@pytest.mark.parametrize("rank", [0, 7])
@pytest.mark.shared_expert_sum
def test_shared_expert_sum_replay(rank):
    parts = [
        torch.randn(1024, 5120, device=fgv.device, dtype=torch.bfloat16)
        for _ in range(8)
    ]
    expected = _reference(parts, rank)
    assert torch.equal(fgv.shared_expert_sum(parts, rank).cpu(), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fgv.shared_expert_sum(parts, rank)
    for part in parts:
        part.normal_()
    result.fill_(torch.nan)
    graph.replay()
    assert torch.equal(result.cpu(), _reference(parts, rank))


def test_shared_expert_sum_invalid_layout():
    x = torch.empty((1024, 5120), dtype=torch.bfloat16, device=fgv.device)
    for parts, rank in (
        ([x] * 7, 0),
        ([x] * 8, 8),
        ([x] * 7 + [x.t()], 1),
        ([x] * 7 + [x.float()], 1),
    ):
        with pytest.raises(ValueError):
            fgv.shared_expert_sum(parts, rank)
