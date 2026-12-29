"""Large-pool regression with a safe, deterministic wrong-page alias in INT32."""

import pytest
import torch

from flaggems_vllm import paged_mqa_logits

pytestmark = [
    pytest.mark.paged_mqa_logits,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required"),
]


@pytest.mark.parametrize("block,storage_offset", [(32, 57024), (64, 108288)])
def test_paged_mqa_large_byte_offsets_and_graph(block, storage_offset):
    stride, page = 116928, 37000
    size = (page + 1) * stride
    free, _ = torch.cuda.mem_get_info()
    if free < size + 512 * 2**20:
        pytest.skip("requires one 4.1 GiB sparse-stride allocation")
    wrapped = (page * stride + 2**31) % 2**32 - 2**31
    assert 0 < wrapped < page * stride
    backing = torch.empty(size, device="cuda", dtype=torch.uint8)
    cache = backing.as_strided(
        (page + 1, block, 1, 132), (stride, 132, 132, 1), storage_offset
    )

    def fill_at(offset, value):
        raw = backing[offset : offset + block * 132]
        raw[: block * 128].fill_(value)
        raw[block * 128 :].view(torch.float32).fill_(1.0)

    # An old INT32 multiplication reads the low alias, not an illegal pointer:
    # it returns 4096 instead of 8192 and is a deterministic silent failure.
    fill_at(storage_offset + wrapped, 0x38)
    fill_at(storage_offset + page * stride, 0x40)
    fill_at(storage_offset, 0x38)
    q = torch.full((1, 32, 128), 0x38, device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    weights = torch.ones((1, 32), device="cuda", dtype=torch.float32)
    lengths = torch.full((1, 1), block, device="cuda", dtype=torch.int32)
    table = torch.full((1, 1), page, device="cuda", dtype=torch.int32)

    def call():
        return paged_mqa_logits(
            (q, None),
            cache,
            weights,
            lengths,
            table,
            None,
            block,
            clean_logits=True,
            block_kv=128,
        )

    out = call()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, torch.full_like(out, 8192.0), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    table.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, torch.full_like(out, 4096.0), rtol=0, atol=0)
    table.fill_(page)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, torch.full_like(out, 8192.0), rtol=0, atol=0)
