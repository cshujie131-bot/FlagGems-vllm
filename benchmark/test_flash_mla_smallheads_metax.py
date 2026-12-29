"""Small-head dispatch versus the prior Q64 kernel; milliseconds, lower is better.

Run separately from distributed or full-model workloads. The Q64 input padding
is prepared outside timing, so the old baseline excludes that extra model cost.
Native decode timing includes GPU compaction, MODEL1 decoding and FP32 sink.
The framework's per-request native prefill adapter is measured separately.
"""

import statistics

import pytest
import torch

from tests._model1_smallhead_inputs import Case, fg

pytestmark = [
    pytest.mark.flash_mla_with_kvcache,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
        reason="C550 MODEL1 path",
    ),
]


def elapsed(fn):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(11):
        a.record()
        fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b))
    return statistics.median(samples[2:])


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize(
    "n,phase", [(16, "decode"), (64, "decode"), (128, "decode"), (1024, "prefill")]
)
@pytest.mark.parametrize("ratio", [0, 2])
def test_smallhead_dispatch_speed(heads, n, phase, ratio):
    torch.manual_seed(1017)
    c = Case(n, ratio, phase)
    q = c.q[:, :, :heads].contiguous()
    sink = c.sink[:heads].contiguous()
    old_q = torch.zeros((n, 1, 64, 512), device="cuda", dtype=q.dtype)
    old_q[:, :, :heads].copy_(q)
    old_sink = torch.full((64,), -float("inf"), device="cuda")
    old_sink[:heads].copy_(sink)

    def call(padded):
        return fg.flash_mla_with_kvcache(
            old_q if padded else q,
            c.k,
            None,
            None,
            512,
            fg.get_mla_metadata()[0],
            softmax_scale=512**-0.5,
            is_fp8_kvcache=True,
            indices=c.si,
            attn_sink=old_sink if padded else sink,
            extra_k_cache=c.e if ratio else None,
            extra_indices_in_kvcache=c.ei if ratio else None,
            topk_length=c.lengths if phase == "prefill" else None,
            extra_topk_length=c.el if ratio and phase == "prefill" else None,
        )[0][:, :, :heads]

    baseline = call(True)
    got = call(False)
    torch.cuda.synchronize()
    torch.testing.assert_close(got, baseline, atol=0.04, rtol=0.02)
    results = {}
    for label, padded in [("Q64", True), ("smallhead_dispatch", False)]:
        call(padded)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(padded)
        results[label] = elapsed(graph.replay)
    print(
        dict(
            n=n,
            phase=phase,
            heads=heads,
            ratio=ratio,
            ms=results,
            speedup=results["Q64"] / results["smallhead_dispatch"],
        )
    )


@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_native_gather_tile_speed(ratio):
    c = Case(64, ratio, "decode")
    q = c.q[:, :, :8].contiguous()
    sink = c.sink[:8].contiguous()

    def call(tile):
        return fg.flash_mla_with_kvcache(
            q,
            c.k,
            None,
            None,
            512,
            fg.get_mla_metadata()[0],
            softmax_scale=512**-0.5,
            is_fp8_kvcache=True,
            indices=c.si,
            attn_sink=sink,
            extra_k_cache=c.e if ratio else None,
            extra_indices_in_kvcache=c.ei if ratio else None,
            packing_block_rows=tile,
        )

    output = call(8)
    candidate = call(16)
    for actual, expected in zip(candidate, output):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    result = {}
    for tile in (8, 16):
        call(tile)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(tile)
        result[tile] = elapsed(graph.replay)
    print(dict(rows=64, ratio=ratio, tile_ms=result, speedup=result[8] / result[16]))
