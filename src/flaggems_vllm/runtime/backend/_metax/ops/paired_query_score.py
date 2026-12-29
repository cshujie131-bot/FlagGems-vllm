"""Score two nearby query rows using the same KV page when their physical tables agree."""

import torch
import triton
import triton.language as tl


@triton.jit
def _load_kv(cache, page_id, stride, PAGE: tl.constexpr):
    pos = tl.arange(0, PAGE)
    d = tl.arange(0, 128)
    base = cache + page_id.to(tl.int64) * stride
    raw = tl.load(base + pos[:, None] * 128 + d[None, :])
    scale = tl.load((base + PAGE * 128).to(tl.pointer_type(tl.float32)) + pos)
    return raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16), scale


@triton.jit
def _score(q, key, scale, weights):
    dots = tl.dot(q, tl.trans(key))
    return tl.sum(tl.maximum(dots * scale[None, :], 0.0) * weights[:, None], 0)


@triton.jit
def _two_queries(
    Q,
    Cache,
    Weights,
    Lengths,
    Tables,
    Output,
    rows,
    width,
    stride,
    tab_stride,
    pages,
    PAGE: tl.constexpr,
    NP: tl.constexpr,
    PAIR: tl.constexpr,
    FILL: tl.constexpr,
):
    r = tl.program_id(1).to(tl.int64) * PAIR
    first = tl.program_id(0) * NP
    i = tl.arange(0, PAGE)
    hh = tl.arange(0, 32)
    dd = tl.arange(0, 128)
    length0 = tl.minimum(tl.load(Lengths + r), width)
    length1 = 0
    if PAIR == 2:
        length1 = tl.minimum(tl.load(Lengths + r + 1, r + 1 < rows, other=0), width)
    if not FILL and first * PAGE >= tl.maximum(length0, length1):
        return
    q0 = (
        tl.load(Q + r * 4096 + hh[:, None] * 128 + dd[None, :])
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.bfloat16)
    )
    w0 = tl.load(Weights + r * 32 + hh)
    if PAIR == 2:
        q1 = (
            tl.load(
                Q + (r + 1) * 4096 + hh[:, None] * 128 + dd[None, :],
                r + 1 < rows,
                other=0,
            )
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.bfloat16)
        )
        w1 = tl.load(Weights + (r + 1) * 32 + hh, r + 1 < rows, other=0.0)
    for part in range(NP):
        logical = first + part
        start = logical * PAGE
        pos = start + i
        s0 = tl.full((PAGE,), -float("inf"), tl.float32)
        if PAIR == 2:
            s1 = tl.full((PAGE,), -float("inf"), tl.float32)
        if start < tl.maximum(length0, length1):
            p0 = tl.load(Tables + r * tab_stride + logical, start < length0, other=0)
            p1 = 0
            if PAIR == 2:
                p1 = tl.load(
                    Tables + (r + 1) * tab_stride + logical, start < length1, other=0
                )
            ref = tl.minimum(
                tl.maximum(tl.where(start < length0, p0, p1), 0), pages - 1
            )
            key, sc = _load_kv(Cache, ref, stride, PAGE)
            if start < length0:
                s0 = _score(q0, key, sc, w0)
            if PAIR == 2:
                if start < length1:
                    p1 = tl.minimum(tl.maximum(p1, 0), pages - 1)
                    if p1 != ref:
                        key, sc = _load_kv(Cache, p1, stride, PAGE)
                    s1 = _score(q1, key, sc, w1)
        if FILL:
            tl.store(
                Output + r * width + pos,
                tl.where(pos < length0, s0, -float("inf")),
                pos < width,
            )
            if PAIR == 2:
                tl.store(
                    Output + (r + 1) * width + pos,
                    tl.where(pos < length1, s1, -float("inf")),
                    (r + 1 < rows) & (pos < width),
                )
        else:
            tl.store(Output + r * width + pos, s0, pos < length0)
            if PAIR == 2:
                tl.store(
                    Output + (r + 1) * width + pos, s1, (r + 1 < rows) & (pos < length1)
                )


def paired_query_logits(
    values, cache, weights, lengths, tables, width, *, pair, pages_per_tile, fused_fill
):
    from flaggems_vllm.ops.data_movement import fill

    rows = values.shape[0]
    page = cache.shape[1]
    if (
        values.dtype != torch.float8_e4m3fn
        or values.numel() != rows * 4096
        or not values.is_contiguous()
        or cache.dtype != torch.uint8
        or page not in (32, 64)
        or cache.shape[2:] != (1, 132)
        or weights.dtype != torch.float32
        or weights.shape != (rows, 32)
        or not weights.is_contiguous()
        or lengths.dtype != torch.int32
        or lengths.numel() != rows
        or not lengths.is_contiguous()
        or tables.dtype != torch.int32
        or tables.shape[0] != rows
        or tables.stride(1) != 1
        or tables.shape[1] * page < width
        or pair not in (1, 2)
        or pages_per_tile not in (1, 2, 4, 8)
    ):
        raise ValueError("invalid C550 H32 row-pair score layout")
    output = torch.empty((rows, width), dtype=torch.float32, device=values.device)
    if not fused_fill:
        fill(output, -float("inf"))
    if rows and width:
        _two_queries[
            (triton.cdiv(width, page * pages_per_tile), triton.cdiv(rows, pair))
        ](
            values.view(torch.uint8),
            cache,
            weights,
            lengths,
            tables,
            output,
            rows,
            width,
            cache.stride(0),
            tables.stride(0),
            cache.shape[0],
            page,
            pages_per_tile,
            pair,
            fused_fill,
            num_warps=4,
            num_stages=1,
        )
    return output
