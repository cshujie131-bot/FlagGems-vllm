# SPDX-License-Identifier: Apache-2.0
"""Attention-packet layouts preserve bits, including nonfinite payloads."""
import pytest
import torch

from flaggems_vllm.ops.rank_row_transpose import rank_row_transpose


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int32, torch.uint8]
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.rank_row_transpose
def test_rank_row_packet_bits(dtype, reverse):
    world, rows, heads, dim = 8, 2, 8, 512
    count = world * rows * heads * dim
    bits = torch.arange(count, dtype=torch.int32)
    if dtype in (torch.bfloat16, torch.float16):
        x = bits.to(torch.uint16).view(dtype)
    elif dtype == torch.float32:
        bits[:4] = torch.tensor([-2147483648, 2139095040, -8388608, 2143363909])
        x = bits.view(dtype)
    else:
        x = bits.to(dtype)
    shape = (rows, world, heads, dim) if reverse else (world, rows, heads, dim)
    x = x.to("cuda").view(shape)
    output_shape = (world, rows, heads, dim) if reverse else (rows, world, heads, dim)
    out = torch.empty(output_shape, dtype=dtype, device=x.device)
    expected = x.view(torch.uint8).permute(1, 0, 2, 3).contiguous()
    rank_row_transpose(x, out, reverse=reverse)
    assert torch.equal(out.view(torch.uint8), expected)


def test_rank_row_graph_reuses_changed_packet():
    x = torch.arange(8 * 17 * 8 * 512, device="cuda", dtype=torch.int32).view(
        8, 17, 8, 512
    )
    out = torch.empty((17, 8, 8, 512), device=x.device, dtype=x.dtype)
    rank_row_transpose(x, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rank_row_transpose(x, out)
    x.add_(19)
    out.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, x.permute(1, 0, 2, 3).contiguous())


def test_rank_row_empty_and_overlap():
    x = torch.empty((8, 0, 8, 512), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((0, 8, 8, 512), device=x.device, dtype=x.dtype)
    assert rank_row_transpose(x, out) is out
    x = torch.empty((8, 8, 8, 512), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="separate"):
        rank_row_transpose(x, x)
