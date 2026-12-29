# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm as fgv
from flaggems_vllm import runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or runtime.device.vendor_name != "metax",
    reason="MetaX native W4A8 required",
)


def case(m, pattern="uniform"):
    torch.manual_seed(905)
    h, i, e, k = 5120, 2304, 24, 6
    x = torch.randn((m, h), device="cuda", dtype=torch.bfloat16) * 0.2
    w1 = torch.randint(
        -(1 << 30), 1 << 30, (e, 2 * i, h // 8), device="cuda", dtype=torch.int32
    )
    w2 = torch.randint(
        -(1 << 30), 1 << 30, (e, h, i // 8), device="cuda", dtype=torch.int32
    )
    s1 = torch.rand((e, 1, 2 * i), device="cuda") * 0.002 + 0.002
    s2 = torch.rand((e, 1, h), device="cuda") * 0.002 + 0.002
    cpu = torch.full((m, k), -1, dtype=torch.int64)
    for row in range(m):
        cpu[row, 0] = 0 if pattern == "hotspot" else row % e
        if row % 4 == 0:
            cpu[row, 1] = 1 if pattern == "hotspot" else (row + 7) % e
    if pattern == "empty":
        cpu.fill_(-1)
    if pattern == "dense":
        cpu.copy_(torch.arange(k)[None, :].expand(m, k))
    counts = [int((cpu == j).sum()) for j in range(e)]
    tw = (
        (torch.arange(k, device="cuda", dtype=torch.float32) * 0.03 + 0.05)[None, :]
        .expand(m, k)
        .contiguous()
    )
    return x, w1, w2, tw, cpu.cuda(), s1, s2, counts


@pytest.mark.parametrize(
    "m,pattern",
    [
        (0, "uniform"),
        (8, "uniform"),
        (64, "uniform"),
        (257, "hotspot"),
        (32, "empty"),
        (64, "dense"),
    ],
)
@pytest.mark.fused_experts_w4a8_grouped
def test_grouped_experts_reference(m, pattern):
    args = case(m, pattern)
    expected = fgv.fused_experts_w4a8(*args[:7])
    actual = fgv.fused_experts_w4a8_grouped(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_grouped_experts_rejects_counts():
    args = list(case(4))
    args[-1] = [-1] * 24
    with pytest.raises(ValueError, match="count"):
        fgv.fused_experts_w4a8_grouped(*args)


@pytest.mark.parametrize("invalid", ["length", "overflow", "dtype", "stride"])
def test_grouped_experts_rejects_invalid_inputs(invalid):
    args = list(case(4))
    if invalid == "length":
        args[-1] = args[-1][:-1]
    elif invalid == "overflow":
        args[-1] = [25] + [0] * 23
    elif invalid == "dtype":
        args[0] = args[0].float()
    else:
        args[0] = torch.empty((4, 10240), device="cuda", dtype=torch.bfloat16)[:, ::2]
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        fgv.fused_experts_w4a8_grouped(*args)


def test_grouped_experts_capture_is_unsupported(monkeypatch):
    args = case(4)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(NotImplementedError, match="eager"):
        fgv.fused_experts_w4a8_grouped(*args)


@pytest.mark.parametrize(
    "rows,pattern", [(64, "uniform"), (257, "hotspot"), (64, "dense")]
)
def test_grouped_activation_fusion_exact(rows, pattern, monkeypatch):
    import importlib

    fusion = importlib.import_module(
        "flaggems_vllm.runtime.backend._metax.fused.silu_clamp_quant"
    )
    args = case(rows, pattern)
    with monkeypatch.context() as patch:
        patch.setattr(fusion, "can_use", lambda *args: False)
        expected = fgv.fused_experts_w4a8_grouped(*args)
    actual = fgv.fused_experts_w4a8_grouped(*args)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
