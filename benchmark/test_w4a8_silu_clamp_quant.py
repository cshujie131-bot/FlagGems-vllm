# SPDX-License-Identifier: Apache-2.0
"""Measured C550 activation+quantization Graph component, not full MoE."""

import json
import statistics

import pytest
import torch

import flaggems_vllm as fgv
from flaggems_vllm.runtime.backend._metax.fused.silu_clamp_quant import silu_clamp_quant

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
    reason="C550 required",
)


@pytest.mark.parametrize("rows", [48, 128, 768, 4096, 16384])
def test_activation_quant_benchmark(rows):
    torch.manual_seed(1017)
    x = (torch.randn((rows, 4608), device="cuda") * 7).bfloat16()
    gate, up = x[:, :2304], x[:, 2304:]

    def old():
        a = fgv.silu_and_mul_with_clamp(gate, up, 10.0)
        return fgv.scaled_int8_quant(a, None, None, True)[:2]

    def new():
        return silu_clamp_quant(gate, up, 10.0)

    reference = old()
    actual = new()
    assert torch.equal(reference[0], actual[0])
    torch.testing.assert_close(reference[1], actual[1], atol=0, rtol=0)
    graphs = {}
    samples = {"old": [], "new": []}
    for name, fn in [("old", old), ("new", new)]:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        graphs[name] = g
    for repeat in range(3):
        for name in ["old", "new"] if repeat % 2 == 0 else ["new", "old"]:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(12):
                graphs[name].replay()
            b.record()
            b.synchronize()
            samples[name].append(a.elapsed_time(b) / 12)
    old_ms, new_ms = (
        statistics.median(samples["old"]),
        statistics.median(samples["new"]),
    )
    print(
        "MOE_ACT_BENCH "
        + json.dumps(
            dict(
                rows=rows,
                cols=2304,
                old_ms=old_ms,
                new_ms=new_ms,
                speedup=old_ms / new_ms,
                samples_ms=samples,
            )
        )
    )
