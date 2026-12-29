# SPDX-License-Identifier: Apache-2.0
import importlib

import torch


def _model1_pitched_cache(pages, block, padding):
    nope = torch.randint(-4, 5, (pages, block, 448)).float()
    rope = torch.randn(pages, block, 64).bfloat16()
    values = torch.cat((nope, rope.float()), -1).reshape(-1, 512)
    data = torch.cat(
        (nope.to(torch.float8_e4m3fn).view(torch.uint8), rope.view(torch.uint8)), -1
    )
    scales = torch.full((pages, block, 8), 127, dtype=torch.uint8)
    raw = torch.cat((data.reshape(pages, -1), scales.reshape(pages, -1)), 1)
    pitch = block * 584 + padding
    backing = torch.zeros((pages, pitch), dtype=torch.uint8, device="cuda")
    backing[:, : block * 584].copy_(raw)
    return backing.as_strided((pages, block, 1, 584), (pitch, 584, 584, 1)), values


fg = importlib.import_module("flaggems_vllm.ops.flash_mla_with_kvcache")


def cache(block, pad):
    c, v = _model1_pitched_cache(192, block, pad)
    t = torch.arange(v.shape[0])[:, None]
    g = torch.arange(7)[None, :]
    ex = ((t + g) % 5 - 2).int()
    v[:, :448] *= torch.exp2(ex.float()).repeat_interleave(64, 1)
    c.as_strided((192, block, 8), (c.stride(0), 8, 1), block * 576)[:, :, :7].copy_(
        (ex + 127).to(torch.uint8).reshape(192, block, 7)
    )
    return c, v


class Case:
    def __init__(self, n, extra, kind="decode", padded_page=True):
        self.n = n
        self.extra = extra
        self.kind = kind
        self.k, self.k_cpu = cache(64, 128 if padded_page else 0)
        self.e, self.e_cpu = cache(32 if extra == 2 else 64, 256 if padded_page else 0)
        self.q = torch.randn(n, 1, 32, 512, device="cuda", dtype=torch.bfloat16) * 0.17
        self.sink = torch.linspace(-2.5, 2.5, 32, device="cuda")
        u = torch.arange(n, device="cuda", dtype=torch.int32)
        pos = u % 1024 + (0 if kind == "prefill" else 1024)
        self.w = 192 if kind == "draft" else 128
        self.lengths = (pos + 1).clamp(max=self.w) if kind != "draft" else (133 - u % 5)
        i = torch.arange(self.w, device="cuda", dtype=torch.int32)
        self.si = ((pos[:, None] + i + u[:, None] * 23) % (192 * 64)).masked_fill(
            i >= self.lengths[:, None], -1
        )[:, None, :]
        self.el = ((pos + 1) // max(extra, 1)).clamp(max=512)
        j = torch.arange(512, device="cuda", dtype=torch.int32)
        self.ei = (
            (j * 5 + u[:, None] * 61) % (self.e.shape[0] * self.e.shape[1])
        ).masked_fill(j >= self.el[:, None], -1)[:, None, :]
        self.si[:, 0, 17] = -1
        self.ei[:, 0, 33] = -1
        if n > 1:
            self.si[-1] = -1
            self.ei[-1] = -1
            self.lengths[-1] = 0
            self.el[-1] = 0

    def qheads(self, h):
        if h == 32:
            return self.q, self.sink
        q = self.q.new_zeros((self.n, 1, h, 512))
        q[:, :, :32].copy_(self.q)
        return q, torch.nn.functional.pad(self.sink, (0, h - 32), value=-float("inf"))

    def paged(self, m, h, bounds=None):
        q, sk = self.qheads(h)
        if bounds is None:
            bounds = self.kind == "prefill"
        return m.flash_mla_with_kvcache(
            q,
            self.k,
            None,
            None,
            512,
            m.get_mla_metadata()[0],
            softmax_scale=512**-0.5,
            is_fp8_kvcache=True,
            indices=self.si,
            attn_sink=sk,
            extra_k_cache=self.e if self.extra else None,
            extra_indices_in_kvcache=self.ei if self.extra else None,
            topk_length=self.lengths if bounds else None,
            extra_topk_length=self.el if bounds and self.extra else None,
        )

    def reference(self, row):
        ix = self.si[row].flatten().cpu().long()
        v = self.k_cpu[ix[(ix >= 0) & (ix < len(self.k_cpu))]]
        if self.extra:
            ix = self.ei[row].flatten().cpu().long()
            v = torch.cat((v, self.e_cpu[ix[(ix >= 0) & (ix < len(self.e_cpu))]]))
        if len(v) == 0:
            return torch.zeros(32, 512), torch.full((32,), float("inf"))
        z = self.q[row, 0].float().cpu() @ v.T * (512**-0.5)
        prob = torch.cat((z, self.sink.cpu()[:, None]), -1).softmax(-1)[:, :-1]
        return prob @ v, z.logsumexp(-1)
