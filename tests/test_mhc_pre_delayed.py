# SPDX-License-Identifier: Apache-2.0
"""Explicit C550 TF32 projection: FP64 coefficients, batch invariance and Graph."""

import pytest
import torch

from flaggems_vllm import mhc_pre_delayed

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550",
    reason="Qualified C550 TF32 projection",
)


def operands():
    torch.manual_seed(731)
    r = torch.randn((256, 4, 5120), device="cuda", dtype=torch.bfloat16)
    r[1].zero_()
    fn = torch.randn((24, 20480), device="cuda") * 0.003
    scale = torch.tensor([0.1, 0.3, 0.2], device="cuda")
    base = torch.randn(24, device="cuda") * 0.1
    pre = torch.rand((256, 4), device="cuda")
    norm = torch.randn(5120, device="cuda", dtype=torch.bfloat16) * 0.3 + 1
    return r, fn, scale, base, pre, norm


@pytest.mark.parametrize("rows", [1, 7, 32, 64, 128, 256])
@pytest.mark.mhc_pre_delayed
def test_tf32_coefficients_batch_and_changed_graph(rows):
    r, fn, scale, base, pre, norm = operands()
    r, pre = r[:rows].contiguous(), pre[:rows].contiguous()

    def call(precision, residual=r, carried=pre):
        return mhc_pre_delayed(
            residual,
            fn,
            scale,
            base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            pre_mix=carried,
            norm_weight=norm,
            norm_eps=1e-6,
            projection_precision=precision,
        )

    actual = call("tf32")
    strict = call("ieee")
    flat = r.float().cpu().reshape(rows, -1)
    mixed = (flat.double() @ fn.double().cpu().t()).float()
    mixed *= torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
    sc, bias = scale.cpu(), base.cpu()
    expected_next = torch.sigmoid(mixed[:, :4] * sc[0] + bias[:4]) + 1e-6
    expected_post = (torch.sigmoid(mixed[:, 4:8] * sc[1] + bias[4:8]) * 2).unsqueeze(-1)
    expected_comb = (mixed[:, 8:] * sc[2] + bias[8:]).reshape(rows, 4, 4).softmax(
        -1
    ) + 1e-6
    expected_comb /= expected_comb.sum(-2, keepdim=True) + 1e-6
    for _ in range(19):
        expected_comb /= expected_comb.sum(-1, keepdim=True) + 1e-6
        expected_comb /= expected_comb.sum(-2, keepdim=True) + 1e-6
    for observed, reference in zip(
        (actual[0], actual[1], actual[3]),
        (expected_post, expected_comb, expected_next),
    ):
        assert float((observed.cpu() - reference).abs().max()) <= 1e-3
    torch.testing.assert_close(actual[2], strict[2], rtol=0, atol=0)
    single = call("tf32", r[:1], pre[:1])
    repeated = call("tf32")
    for whole, first, again in zip(actual, single, repeated):
        torch.testing.assert_close(whole[:1], first, rtol=0, atol=0)
        torch.testing.assert_close(whole, again, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call("tf32")
    r.mul_(0.75)
    pre.add_(0.05)
    fn.add_(1e-5)
    scale.add_(0.01)
    base.add_(0.001)
    expected = call("tf32")
    for value in captured:
        value.fill_(float("nan"))
    graph.replay()
    for observed, reference in zip(captured, expected):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_tf32_projection_rejects_unknown_precision():
    r, fn, scale, base, pre, norm = operands()
    with pytest.raises(ValueError, match="projection_precision"):
        mhc_pre_delayed(
            r[:1],
            fn,
            scale,
            base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            pre_mix=pre[:1],
            norm_weight=norm,
            projection_precision="unqualified",
        )
