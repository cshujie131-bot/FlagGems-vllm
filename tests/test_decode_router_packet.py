# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode packets must preserve every bit across TP inputs and graph replay."""

import pytest
import torch

import flaggems_vllm as fgv

pytestmark = pytest.mark.skipif(
    fgv.vendor_name != "metax", reason="MetaX fused packet transport"
)


@pytest.mark.pack_decode_router_fields
@pytest.mark.unpack_decode_router_fields
@pytest.mark.parametrize("quantized", [False, True])
def test_decode_packet_replay(quantized):
    rows = 64 if quantized else 32
    dtype = torch.int8 if quantized else torch.bfloat16
    h = torch.randint(-90, 90, (rows, 5120), device=fgv.device).to(dtype)
    logits = torch.randn((rows, 384), device=h.device)
    ids = torch.arange(rows, dtype=torch.int32, device=h.device)
    scale = torch.rand((rows, 1), device=h.device) if quantized else None

    def exchange():
        raw = fgv.pack_decode_router_fields(h, logits, ids, scale=scale)
        return fgv.unpack_decode_router_fields(
            torch.cat([raw, raw]), h, logits, ids, 2, scale=scale
        )

    exchange()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x, y, extra = exchange()

    inputs = [h, logits, scale, ids] if quantized else [h, logits, ids]
    outputs = [x, y, *extra]
    for value in (19, 71):
        for index, operand in enumerate(inputs):
            operand.fill_(value + index)
        logits[0, 0] = float("nan")
        logits[0, 1] = -0.0
        for result in outputs:
            result.zero_()
        graph.replay()
        for actual, operand in zip(outputs, inputs):
            expected = torch.cat([operand, operand])
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
