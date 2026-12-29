# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ragged receive counts retain route ownership, padding and Graph updates."""
import pytest
import torch

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._metax.ops.moe_align_block_size import (
    moe_align_block_size,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or runtime.device.vendor_name != "metax",
    reason="MetaX alignment backend required",
)


def check(ids, result, block, mapping=None, ignore=False):
    flat = ids.cpu().flatten().tolist()
    sorted_ids, experts, count = [x.cpu() for x in result]
    used = int(count.item())
    cursor = 0
    for expert in range(24):
        expected = [j for j, x in enumerate(flat) if x == expert]
        if mapping is not None and ignore and mapping[expert] < 0:
            expected = []
        padded = (len(expected) + block - 1) // block * block
        segment = sorted_ids[cursor : cursor + padded].tolist()
        assert sorted(x for x in segment if x < len(flat)) == expected
        assert all(x == len(flat) for x in segment if x >= len(flat))
        local = expert if mapping is None else mapping[expert]
        assert experts[cursor // block : (cursor + padded) // block].tolist() == [
            local
        ] * (padded // block)
        cursor += padded
    assert used == cursor
    assert (sorted_ids[used:] == len(flat)).all()


@pytest.mark.parametrize("rows", [0, 7, 257, 4099])
@pytest.mark.parametrize("block", [16, 64])
@pytest.mark.parametrize("mode", ["local", "mapped", "filtered"])
def test_ragged_routes(rows, block, mode):
    ids = torch.randint(-1, 27, (rows, 6), dtype=torch.int64, device="cuda")
    mapping = (
        None if mode == "local" else [-1 if e % 3 == 0 else 23 - e for e in range(24)]
    )
    device_map = (
        None
        if mapping is None
        else torch.tensor(mapping, device="cuda", dtype=torch.int32)
    )
    result = moe_align_block_size(
        ids, block, 24, device_map, ignore_invalid_experts=mode == "filtered"
    )
    if rows:
        check(ids, result, block, mapping, mode == "filtered")
    else:
        assert result[2].item() == 0


def test_ragged_alignment_changing_routes_graph():
    ids = torch.randint(-1, 27, (37, 6), dtype=torch.int32, device="cuda")
    moe_align_block_size(ids, 16, 24)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = moe_align_block_size(ids, 16, 24)
    for _ in range(3):
        ids.random_(-1, 27)
        graph.replay()
        check(ids, result, 16)
