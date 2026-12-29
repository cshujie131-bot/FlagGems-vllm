# SPDX-License-Identifier: Apache-2.0
"""Exact C550 conversion and public paged-score/TopK Graph regressions."""

import math

import pytest
import torch
import triton
import triton.language as tl

from flaggems_vllm import paged_mqa_logits, persistent_topk
from flaggems_vllm.ops.data_movement import fill
from flaggems_vllm.ops.paged_mqa import _paged_mqa_logits_kernel

pytestmark = [
    pytest.mark.paged_mqa_logits,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
        reason="C550 native conversion path",
    ),
]


@triton.jit
def _convert_all_bytes(X, Y):
    index = tl.arange(0, 256)
    values = tl.load(X + index).to(tl.float8e4nv, bitcast=True)
    tl.store(Y + index, values.to(tl.bfloat16))


def test_native_conversion_all_e4m3fn_bytes():
    bits = torch.arange(256, dtype=torch.int32, device="cuda").to(torch.uint8)
    output = torch.empty(256, dtype=torch.bfloat16, device="cuda")
    _convert_all_bytes[(1,)](bits, output)
    expected = []
    for byte in range(256):
        exponent, mantissa = (byte >> 3) & 15, byte & 7
        value = (
            math.nan
            if exponent == 15 and mantissa == 7
            else (
                mantissa * 2**-9
                if exponent == 0
                else (1 + mantissa / 8) * 2 ** (exponent - 7)
            )
        )
        expected.append(-value if byte & 128 else value)
    reference = torch.tensor(expected).to(torch.bfloat16)
    actual = output.cpu()
    torch.testing.assert_close(actual, reference, atol=0, rtol=0, equal_nan=True)
    assert torch.equal(
        torch.signbit(actual[[0, 128]]), torch.signbit(reference[[0, 128]])
    )


def make_inputs(rows, page, heads, next_n=1, padding=0):
    torch.manual_seed(1017 + rows + page + heads)
    width = 515
    batch = rows // next_n
    columns = triton.cdiv(width, page)
    pool = columns * max(batch, 1)
    stride = page * 132 + padding
    raw = torch.zeros((pool, stride), device="cuda", dtype=torch.uint8)
    cache = torch.as_strided(raw, (pool, page, 1, 132), (stride, 132, 132, 1))
    keys = torch.randn((pool, page, 128), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand((pool, page), device="cuda") * 0.125 + 0.0625
    raw[:, : page * 128].copy_(keys.view(torch.uint8).reshape(pool, -1))
    raw[:, page * 128 : page * 132].copy_(scales.view(torch.uint8))
    query = torch.randn((batch, next_n, heads, 128), device="cuda").to(
        torch.float8_e4m3fn
    )
    weights = torch.randn((rows, heads), device="cuda")
    lengths = torch.full((batch, next_n), width, dtype=torch.int32, device="cuda")
    if rows:
        lengths.view(-1)[0] = 0
    if rows > 1:
        lengths.view(-1)[1] = page + 1
    tables = (
        torch.stack(
            [torch.randperm(pool, device="cuda")[:columns] for _ in range(batch)]
        ).int()
        if batch
        else torch.empty((0, columns), device="cuda", dtype=torch.int32)
    )
    return query, cache, weights, lengths, tables, width, keys, scales


def manual_decode_score(query, cache, weights, lengths, tables, width):
    """Frozen software-decoder baseline, including identical clean fill."""
    batch, next_n, heads, _ = query.shape
    rows = batch * next_n
    page = cache.shape[1]
    output = torch.empty((rows, width), device=query.device, dtype=torch.float32)
    fill(output, -float("inf"))
    if rows and width:
        _paged_mqa_logits_kernel[(triton.cdiv(width, 128), rows)](
            query.view(torch.uint8),
            cache,
            weights,
            tables,
            output,
            lengths,
            rows,
            width,
            heads,
            128,
            width,
            page,
            tables.shape[1],
            cache.shape[0],
            heads * 128,
            cache.stride(0),
            tables.stride(0),
            width,
            heads,
            BLOCK_KV=128,
            BLOCK_D=128,
            NUM_BLOCKS=128 // page,
            NATIVE_FP8=False,
            NATIVE_BF16_CONVERSION=False,
            NEXT_N=next_n,
            CTX_PER_ROW=lengths.ndim == 2,
            BT_PER_ROW=tables.shape[0] == rows,
        )
    return output


def public_score(inputs):
    q, cache, weights, lengths, tables, width, _, _ = inputs
    return paged_mqa_logits(
        (q, None),
        cache,
        weights,
        lengths,
        tables,
        None,
        width,
        clean_logits=True,
        block_kv=128,
    )


@pytest.mark.parametrize("page,padding", [(32, 0), (64, 0), (64, 256)])
@pytest.mark.parametrize("heads,next_n", [(16, 1), (32, 1), (32, 2), (64, 1)])
def test_public_score_and_topk_match_manual_decode(page, padding, heads, next_n):
    inputs = make_inputs(6, page, heads, next_n, padding)
    expected = manual_decode_score(*inputs[:6])
    actual = public_score(inputs)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    workspace = torch.empty(8 * 1024**2, device="cuda", dtype=torch.uint8)
    old_ids = torch.empty((6, 512), device="cuda", dtype=torch.int32)
    new_ids = torch.empty_like(old_ids)
    for scores, indices in [(expected, old_ids), (actual, new_ids)]:
        persistent_topk(
            scores, inputs[3], indices, workspace, 512, inputs[5], stable=True
        )
    assert torch.equal(old_ids, new_ids)
    assert torch.isneginf(actual[0]).all()


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 8, 12, 20])
def test_public_changing_input_graph_and_fp64_oracle(rows):
    inputs = make_inputs(rows, 64, 32)
    for _ in range(2):
        public_score(inputs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = public_score(inputs)
    query, cache, weights, lengths, table, width, keys, scales = inputs
    query.copy_((query.float() * -0.5).to(query.dtype))
    weights.add_(0.0625)
    table.copy_(table.flip(1))
    lengths.fill_(width)
    if rows > 1:
        lengths.view(-1)[-1] = 0
    actual.fill_(math.nan)
    graph.replay()
    torch.cuda.synchronize()
    cq, cw = query.float().cpu().double(), weights.cpu().double()
    ck, cs, ct = keys.float().cpu().double(), scales.cpu().double(), table.cpu()
    expected = torch.full((rows, width), -math.inf, dtype=torch.float64)
    for row in range(rows):
        count = int(lengths.view(-1)[row].item())
        logical = torch.arange(count)
        physical = ct[row, logical // 64].long()
        k = ck[physical, logical % 64]
        scale = cs[physical, logical % 64]
        expected[row, :count] = (
            (cq[row, 0] @ k.T * scale).relu() * cw[row, :, None]
        ).sum(0)
    torch.testing.assert_close(actual.double().cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("rows,width", [(0, 515), (3, 0)])
def test_empty_public_score(rows, width):
    inputs = list(make_inputs(rows, 64, 32))
    inputs[5] = width
    output = public_score(inputs)
    assert output.shape == (rows, width)
