"""H4/H8 native/FGV dispatch, with independent MODEL1 values and changed Graph input."""

import pytest
import torch

from ._model1_smallhead_inputs import Case, fg

pytestmark = [
    pytest.mark.flash_mla_with_kvcache,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
        reason="C550 MODEL1 path",
    ),
]


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize(
    "n,phase",
    [
        (1, "decode"),
        (8, "decode"),
        (32, "decode"),
        (64, "decode"),
        (128, "decode"),
        (256, "prefill"),
        (16, "draft"),
        (64, "draft"),
    ],
)
@pytest.mark.parametrize("ratio", [0, 2])
def test_small_heads_model1_cpu_reference_and_changed_graph(heads, n, phase, ratio):
    if phase == "draft" and ratio:
        pytest.skip("SWA-only draft")
    torch.manual_seed(1017 + n + heads + ratio)
    c = Case(n, ratio, phase)
    q = c.q[:, :, :heads].contiguous()
    sink = c.sink[:heads].contiguous()

    def call():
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
            topk_length=c.lengths if phase == "prefill" else None,
            extra_topk_length=c.el if ratio and phase == "prefill" else None,
        )

    def check(out, lse):
        for row in sorted(set([0, n // 2, n - 1])):
            want, want_lse = c.reference(row)
            torch.testing.assert_close(
                out[row, 0].float().cpu(), want[:heads], atol=0.04, rtol=0.02
            )
            torch.testing.assert_close(
                lse[row, :, 0].cpu(), want_lse[:heads], atol=0.04, rtol=0.02
            )

    out, lse = call()
    torch.cuda.synchronize()
    check(out, lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = call()
    q.mul_(0.91)
    sink.add_(0.0625)
    c.si[0, 0, :17] = -1
    c.si[0, 0, 20] = c.k.shape[0] * c.k.shape[1] + 3
    c.q[:, :, :heads].copy_(q)
    c.sink[:heads].copy_(sink)
    graph.replay()
    torch.cuda.synchronize()
    check(out, lse)


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("rows", [32, 64, 128])
@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_packed_gather_tile_keeps_output_and_changed_graph(heads, rows, ratio):
    c = Case(rows, ratio, "decode")
    q = c.q[:, :, :heads].contiguous()
    sink = c.sink[:heads].contiguous()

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

    expected = call(8)
    for tile in (4, 16):
        actual = call(tile)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = call(16)
    q.mul_(-0.5)
    sink.add_(0.125)
    c.si[:, 0, :3] = -1
    c.si[0, 0, 20] = c.k.shape[0] * c.k.shape[1] + 3
    for value in actual:
        value.fill_(float("nan"))
    graph.replay()
    expected = call(8)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", [0, 3, 32, True])
def test_packed_gather_tile_rejects_invalid_config(invalid):
    c = Case(1, 0, "decode")
    with pytest.raises(ValueError, match="packing_block_rows"):
        fg.flash_mla_with_kvcache(
            c.q,
            c.k,
            None,
            None,
            512,
            fg.get_mla_metadata()[0],
            indices=c.si,
            packing_block_rows=invalid,
        )
