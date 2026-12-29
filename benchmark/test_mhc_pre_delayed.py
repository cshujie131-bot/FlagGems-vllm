# SPDX-License-Identifier: Apache-2.0
"""Complete public delayed-pre call including allocation and BF16 norm boundary."""

import statistics

import pytest
import torch

from flaggems_vllm import mhc_pre_delayed

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
    reason="C550 TF32 projection",
)


@pytest.mark.parametrize("rows", [1, 32, 64, 128, 256])
def test_tf32_delayed_pre_speed(rows):
    torch.manual_seed(731)
    r = torch.randn((rows, 4, 5120), device="cuda", dtype=torch.bfloat16)
    fn = torch.randn((24, 20480), device="cuda") * 0.003
    scale = torch.tensor([0.1, 0.3, 0.2], device="cuda")
    base = torch.randn(24, device="cuda") * 0.1
    pre = torch.rand((rows, 4), device="cuda")
    norm = torch.ones(5120, device="cuda", dtype=torch.bfloat16)
    graphs = {}
    for mode in ["ieee", "tf32"]:

        def call():
            return mhc_pre_delayed(
                r,
                fn,
                scale,
                base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
                pre_mix=pre,
                norm_weight=norm,
                projection_precision=mode,
            )

        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        graphs[mode] = graph
    samples = {mode: [] for mode in graphs}
    for trial in range(9):
        modes = list(graphs)
        if trial % 2:
            modes.reverse()
        for mode in modes:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(8):
                graphs[mode].replay()
            end.record()
            end.synchronize()
            if trial:
                samples[mode].append(start.elapsed_time(end) / 8)
    med = {mode: statistics.median(v) for mode, v in samples.items()}
    print(
        dict(
            rows=rows,
            median_ms=med,
            samples_ms=samples,
            speedup=med["ieee"] / med["tf32"],
        )
    )
