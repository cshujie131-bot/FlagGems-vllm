# SPDX-License-Identifier: Apache-2.0
"""Independent hash reference and changing-size tuning-cache contracts."""
import pytest
import torch

import flaggems_vllm as gems
from flaggems_vllm import runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _inputs(rows, dtype):
    history = torch.randint(-2, 103, (rows, 4), dtype=dtype)
    token_map = torch.arange(101, dtype=torch.int32) % 97
    multipliers = torch.tensor(
        [[123, 451, 789, 923], [71, 131, 151, 163]], dtype=torch.int64
    )
    primes = torch.arange(101, 149, dtype=torch.int64).view(2, 3, 8)
    offsets = torch.arange(48, dtype=torch.int64).view(2, 24) * 1000
    return [
        x.to(gems.device) for x in (history, token_map, multipliers, primes, offsets)
    ]


def _reference(args):
    history, token_map, multipliers, primes, offsets = [x.cpu() for x in args]
    rows, layers = history.shape[0], multipliers.shape[0]
    out = torch.empty(rows, layers, 24, dtype=torch.int32)
    blocked = torch.zeros(rows, dtype=torch.bool)
    rolling = torch.zeros(rows, layers, dtype=torch.int64)
    for shift in range(4):
        raw = history[:, shift].long()
        known = (raw >= 0) & (raw < token_map.numel())
        blocked |= ~known
        values = torch.where(
            blocked, 2, token_map[raw.clamp(0, token_map.numel() - 1)].long()
        )
        rolling ^= values[:, None] * multipliers[None, :, shift]
        if shift:
            out[:, :, (shift - 1) * 8 : shift * 8] = (
                rolling[:, :, None] % primes[None, :, shift - 1, :]
                + offsets[None, :, (shift - 1) * 8 : shift * 8]
            )
    return out


@pytest.mark.parametrize("rows", [0, 1, 48, 49, 51, 256, 324, 4053, 4068, 8192])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.engram_ngram_hash
def test_hash_size_buckets(rows, dtype):
    args = _inputs(rows, dtype)
    actual = gems.engram_ngram_hash(*args, 2)
    torch.testing.assert_close(actual.cpu(), _reference(args), rtol=0, atol=0)


@pytest.mark.skipif(runtime.device.vendor_name != "metax", reason="MetaX tuning key")
def test_hash_unseen_extent_graph():
    gems.engram_ngram_hash(*_inputs(300, torch.int32), 2)
    args = _inputs(324, torch.int32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = gems.engram_ngram_hash(*args, 2)
    for _ in range(2):
        args[0].random_(-2, 103)
        graph.replay()
        torch.testing.assert_close(actual.cpu(), _reference(args), rtol=0, atol=0)
