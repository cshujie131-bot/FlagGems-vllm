# SPDX-License-Identifier: Apache-2.0
"""Prequantized transport preserves the native BF16 expert path exactly."""

import pytest
import torch

import flaggems_vllm as gems
from flaggems_vllm import runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or runtime.device.vendor_name != "metax",
    reason="MetaX native experts required",
)


def _case(rows):
    h, i, e, global_e, topk = 5120, 2304, 2, 32, 6
    x = torch.randn(rows, h, device=gems.device, dtype=torch.bfloat16) * 0.2
    w1 = torch.randint(
        -(1 << 30), 1 << 30, (e, 2 * i, h // 8), device=gems.device, dtype=torch.int32
    )
    w2 = torch.randint(
        -(1 << 30), 1 << 30, (e, h, i // 8), device=gems.device, dtype=torch.int32
    )
    s1 = torch.full((e, 1, 2 * i), 0.003, device=gems.device)
    s2 = torch.full((e, 1, h), 0.003, device=gems.device)
    ids = torch.randint(global_e, (rows, topk), device=gems.device, dtype=torch.int32)
    weights = torch.full((rows, topk), 1 / topk, device=gems.device)
    mapping = torch.full((global_e,), -1, device=gems.device, dtype=torch.int32)
    mapping[4:6] = torch.arange(e, device=gems.device, dtype=torch.int32)
    return (
        x,
        (w1, w2, weights, ids, s1, s2),
        dict(global_num_experts=global_e, expert_map=mapping),
    )


@pytest.mark.parametrize("rows", [0, 1, 48, 257])
@pytest.mark.fused_experts_w4a8
def test_prequantized_expert_exact(rows):
    x, args, kwargs = _case(rows)
    reference = gems.fused_experts_w4a8(x, *args, **kwargs)
    q, scale, _ = gems.scaled_int8_quant(x, None, None, True)
    actual = gems.fused_experts_w4a8(q, *args, input_scale=scale, **kwargs)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_prequantized_expert_changing_input_graph():
    x, args, kwargs = _case(48)

    def compute():
        q, scale, _ = gems.scaled_int8_quant(x, None, None, True)
        return gems.fused_experts_w4a8(q, *args, input_scale=scale, **kwargs)

    compute()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = compute()
    for _ in range(2):
        x.normal_(std=0.2)
        args[3].random_(32)
        graph.replay()
        reference = gems.fused_experts_w4a8(x, *args, **kwargs)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("invalid", ["shape", "dtype", "stride", "device"])
def test_prequantized_scale_rejected(invalid):
    x, args, kwargs = _case(3)
    q, scale, _ = gems.scaled_int8_quant(x, None, None, True)
    scale = {
        "shape": scale[:2],
        "dtype": scale.half(),
        "stride": torch.empty(6, 1, device=gems.device)[::2],
        "device": scale.cpu(),
    }[invalid]
    with pytest.raises(ValueError, match="per-row scales"):
        gems.fused_experts_w4a8(q, *args, input_scale=scale, **kwargs)


@pytest.mark.parametrize("rows", [8, 48, 128])
def test_activation_fusion_full_expert_exact(rows, monkeypatch):
    import importlib

    fusion = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.fused.silu_clamp_quant"
    )
    x, args, kwargs = _case(rows)
    with monkeypatch.context() as patch:
        patch.setattr(fusion, "can_use", lambda *args: False)
        expected = gems.fused_experts_w4a8(x, *args, **kwargs)
    actual = gems.fused_experts_w4a8(x, *args, **kwargs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_activation_fusion_full_expert_graph(monkeypatch):
    import importlib

    fusion = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.fused.silu_clamp_quant"
    )
    x, args, kwargs = _case(48)

    def candidate():
        return gems.fused_experts_w4a8(x, *args, **kwargs)

    candidate()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = candidate()
    x.normal_(std=0.3)
    args[3].random_(32)
    actual.fill_(torch.nan)
    graph.replay()
    torch.cuda.synchronize()
    with monkeypatch.context() as patch:
        patch.setattr(fusion, "can_use", lambda *args: False)
        expected = candidate()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
