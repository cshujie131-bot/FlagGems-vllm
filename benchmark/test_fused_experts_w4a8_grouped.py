# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Whole-chain timing; initialization, sorting and output restoration are included."""
import pytest
import torch

import flaggems_vllm as fgv
from flaggems_vllm import runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or runtime.device.vendor_name != "metax",
    reason="MetaX only",
)


def latency(fn, repeat=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeat


@pytest.mark.parametrize("m", [32, 128, 1024, 4096])
@pytest.mark.parametrize("pattern", ["sparse", "hotspot"])
def test_grouped_experts_whole_chain(m, pattern):
    h, i, e, k = 5120, 2304, 24, 6
    torch.manual_seed(906)
    x = torch.randn((m, h), device="cuda", dtype=torch.bfloat16) * 0.2
    w1 = torch.randint(
        -(1 << 30), 1 << 30, (e, 2 * i, h // 8), device="cuda", dtype=torch.int32
    )
    w2 = torch.randint(
        -(1 << 30), 1 << 30, (e, h, i // 8), device="cuda", dtype=torch.int32
    )
    s1 = torch.rand((e, 1, 2 * i), device="cuda") * 0.002 + 0.002
    s2 = torch.rand((e, 1, h), device="cuda") * 0.002 + 0.002
    ids = torch.full((m, k), -1, dtype=torch.int64)
    for row in range(m):
        if pattern == "hotspot":
            ids[row] = torch.arange(k)
        else:
            ids[row, 0] = row % e
            if row % 4 == 0:
                ids[row, 1] = (row + 7) % e
    counts = [int((ids == j).sum()) for j in range(e)]
    tw = torch.full((m, k), 1 / k, device="cuda")
    args = (x, w1, w2, tw, ids.cuda(), s1, s2)
    baseline = lambda: fgv.fused_experts_w4a8(*args)
    candidate = lambda: fgv.fused_experts_w4a8_grouped(*args, counts)
    torch.testing.assert_close(candidate(), baseline(), rtol=0, atol=0)
    base_ms = latency(baseline)
    candidate_ms = latency(candidate)
    print(
        dict(
            m=m,
            pattern=pattern,
            baseline_ms=base_ms,
            grouped_ms=candidate_ms,
            speedup=base_ms / candidate_ms,
        )
    )
