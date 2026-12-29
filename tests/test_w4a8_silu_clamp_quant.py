# SPDX-License-Identifier: Apache-2.0
"""Fused activation retains the exact old BF16 store and INT8 row scale."""

import pytest
import torch

import flaggems_vllm as fgv
from flaggems_vllm.runtime.backend._metax.fused.silu_clamp_quant import (
    can_use,
    silu_clamp_quant,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
    reason="C550 measured fusion domain",
)


def reference(gate, up, limit):
    value = fgv.silu_and_mul_with_clamp(gate, up, limit)
    q, scale, _ = fgv.scaled_int8_quant(value, None, None, True)
    return q, scale


@pytest.mark.parametrize(
    "rows,limit", [(48, 10.0), (128, 10.0), (768, 10.0), (4096, 10.0), (48, 9.95)]
)
def test_activation_quant_exact_and_changing_graph(rows, limit):
    torch.manual_seed(1017)
    packed = (torch.randn((rows, 4608), device="cuda") * 7).bfloat16()
    packed[::3] = 0
    packed[0, :8] = torch.tensor(
        [0.0, -0.0, 10.0, -10.0, 10.0625, -10.0625, 1000.0, -1000.0], device="cuda"
    )
    gate, up = packed[:, :2304], packed[:, 2304:]
    assert can_use(gate, up)
    want = reference(gate, up, limit)
    actual = silu_clamp_quant(gate, up, limit)
    assert torch.equal(actual[0], want[0])
    torch.testing.assert_close(actual[1], want[1], atol=0, rtol=0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = silu_clamp_quant(gate, up, limit)
    packed.mul_(-0.5)
    packed[-1] = 0
    actual[0].fill_(-128)
    actual[1].fill_(torch.nan)
    graph.replay()
    torch.cuda.synchronize()
    want = reference(gate, up, limit)
    assert torch.equal(actual[0], want[0])
    torch.testing.assert_close(actual[1], want[1], atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,cols,dtype",
    [
        (1, 2304, torch.bfloat16),
        (6, 2304, torch.bfloat16),
        (48, 1536, torch.bfloat16),
        (48, 2304, torch.float32),
    ],
)
def test_outside_measured_domain_keeps_composition(rows, cols, dtype):
    x = torch.empty((rows, cols * 2), device="cuda", dtype=dtype)
    assert not can_use(x[:, :cols], x[:, cols:])
