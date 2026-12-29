# SPDX-License-Identifier: Apache-2.0
"""C550 public score+TopK vs frozen software decoding, alternating Graph samples.

Run: pytest -s benchmark/test_paged_mqa.py. Input allocation and compilation
are outside timing. Each record reports median GPU-event milliseconds over
three alternating samples, eight Graph replays per sample. This measures the
scorer/selector component, not the model or TP communication.
"""

import json
import statistics

import pytest
import torch
import triton

from flaggems_vllm import paged_mqa_logits, persistent_topk
from flaggems_vllm.ops.data_movement import fill
from flaggems_vllm.ops.paged_mqa import _paged_mqa_logits_kernel

pytestmark = [
    pytest.mark.paged_mqa_logits,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
        reason="C550 native conversion benchmark",
    ),
]


SHAPES = [
    (1, 64, 16384, 66624, False),
    (8, 64, 4096, 66624, False),
    (8, 64, 16384, 66624, False),
    (8, 64, 65536, 66624, False),
    (20, 64, 16384, 66624, False),
    (8, 32, 8192, 33312, False),
    (1024, 64, 8192, 16384, True),
    (1024, 64, 16384, 16384, True),
    (1024, 32, 8192, 8192, True),
]


@pytest.mark.parametrize("rows,page,context,width,causal", SHAPES)
def test_paged_mqa_conversion_benchmark(rows, page, context, width, causal):
    torch.manual_seed(1017)
    columns = triton.cdiv(width, page)
    raw = torch.zeros((columns, page * 132), device="cuda", dtype=torch.uint8)
    cache = raw.as_strided((columns, page, 1, 132), (page * 132, 132, 132, 1))
    keys = torch.randn((columns, page, 128), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand((columns, page), device="cuda") * 0.125 + 0.0625
    raw[:, : page * 128].copy_(keys.view(torch.uint8).reshape(columns, -1))
    raw[:, page * 128 :].copy_(scales.view(torch.uint8))
    query = torch.randn((rows, 1, 32, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn((rows, 32), device="cuda")
    tables = torch.randperm(columns, device="cuda").int().repeat(rows, 1)
    lengths = torch.full((rows, 1), context, device="cuda", dtype=torch.int32)
    if causal:
        step = 8 if page == 64 else 4
        lengths[:, 0] = torch.arange(rows, device="cuda") * step + 1
        if context > rows * step:
            lengths.add_(context - rows * step)
    workspace = torch.empty(8 * 1024**2, device="cuda", dtype=torch.uint8)

    def call(native):
        if native:
            score = paged_mqa_logits(
                (query, None),
                cache,
                weights,
                lengths,
                tables,
                None,
                width,
                clean_logits=True,
                block_kv=128,
            )
        else:
            score = torch.empty((rows, width), device="cuda", dtype=torch.float32)
            fill(score, -float("inf"))
            _paged_mqa_logits_kernel[(triton.cdiv(width, 128), rows)](
                query.view(torch.uint8),
                cache,
                weights,
                tables,
                score,
                lengths,
                rows,
                width,
                32,
                128,
                width,
                page,
                columns,
                columns,
                32 * 128,
                cache.stride(0),
                tables.stride(0),
                width,
                32,
                BLOCK_KV=128,
                BLOCK_D=128,
                NUM_BLOCKS=128 // page,
                NATIVE_FP8=False,
                NATIVE_BF16_CONVERSION=False,
                NEXT_N=1,
                CTX_PER_ROW=True,
                BT_PER_ROW=True,
            )
        ids = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
        persistent_topk(score, lengths, ids, workspace, 512, width, stable=True)
        return score, ids

    expected, expected_ids = call(False)
    actual, actual_ids = call(True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(actual_ids, expected_ids)
    graphs = {}
    for native in [False, True]:
        for _ in range(3):
            call(native)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(native)
        graphs[native] = graph
    samples = {False: [], True: []}
    for repeat in range(3):
        for native in [False, True] if repeat % 2 == 0 else [True, False]:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(8):
                graphs[native].replay()
            end.record()
            end.synchronize()
            samples[native].append(start.elapsed_time(end) / 8)
    old, new = statistics.median(samples[False]), statistics.median(samples[True])
    print(
        "PAGED_MQA_BENCH "
        + json.dumps(
            dict(
                rows=rows,
                page=page,
                context=context,
                width=width,
                causal=causal,
                baseline_ms=old,
                native_ms=new,
                speedup=old / new,
                samples_ms=samples,
            )
        )
    )
