# SPDX-License-Identifier: Apache-2.0
"""C550 MODEL1 sparse-list packing for the native BF16 attention API.

No query shares another query's indices. GPU compaction preserves holes,
physical page pitch and empty rows; the sink retains FP32 precision.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def compact_ids(
    S,
    E,
    O,
    L,
    N,
    SW: tl.constexpr,
    EW: tl.constexpr,
    SS: tl.constexpr,
    ES: tl.constexpr,
    MAIN_CAP: tl.constexpr,
    EXTRA_CAP: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, B)
    a = tl.load(S + row * SS + j, j < SW, -1)
    if EW:
        e = tl.load(E + row * ES + j - SW, (j >= SW) & (j < SW + EW), -1)
        a = tl.where(j < SW, a, e)
    valid = (j < SW + EW) & (a >= 0) & (a < tl.where(j < SW, MAIN_CAP, EXTRA_CAP))
    dst = tl.cumsum(valid.to(tl.int32)) - 1
    # Bit 30 selects the compressed cache; indices remain physical addresses.
    code = a | tl.where(j >= SW, 1 << 30, 0)
    tl.store(O + row * (SW + EW) + dst, code, valid)
    tl.store(L + row, tl.sum(valid.to(tl.int32)))


@triton.jit
def gather_kv(
    K,
    E,
    IDS,
    L,
    O,
    SK: tl.constexpr,
    SE: tl.constexpr,
    BK: tl.constexpr,
    BE: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * R + tl.arange(0, R)
    f = tl.arange(0, 512)
    length = tl.load(L + row)
    code = tl.load(IDS + row * W + j, (j < W) & (j < length), 0)
    extra = (code & (1 << 30)) != 0
    idx = (code & ((1 << 30) - 1)).to(tl.int64)
    block = tl.where(extra, BE, BK)
    page = idx // block
    off = idx % block
    base = tl.where(extra, E + page * SE, K + page * SK)
    packed = base + off * 576
    valid = (j < W) & (j < length)
    x = tl.load(packed[:, None] + f[None, :], valid[:, None] & (f[None, :] < 448), 0)
    ex = tl.load(
        base[:, None] + block[:, None] * 576 + off[:, None] * 8 + f[None, :] // 64,
        valid[:, None] & (f[None, :] < 448),
        127,
    )
    scale = (ex.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    value = x.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale
    rope = (packed + 448).to(tl.pointer_type(tl.bfloat16))
    rv = tl.load(
        rope[:, None] + f[None, :] - 448, valid[:, None] & (f[None, :] >= 448), 0.0
    )
    value = tl.where(f[None, :] < 448, value, rv)
    tl.store(O + (row * W + j[:, None]) * 512 + f[None, :], value, j[:, None] < W)


@triton.jit
def sink_scale(
    O,
    LSE,
    S,
    L,
    Y,
    LSE_OUT,
    H: tl.constexpr,
    OS: tl.constexpr,
    LS: tl.constexpr,
    LH: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    f = tl.arange(0, T)
    z = tl.load(LSE + row * LS + h * LH)
    sink = tl.load(S + h)
    tl.store(LSE_OUT + row * H + h, tl.where(tl.load(L + row) > 0, z, float("inf")))
    a = 1.0 / (1.0 + tl.exp(sink - z))
    a = tl.where(tl.load(L + row) > 0, a, 0.0)
    value = tl.load(O + row * OS + h * 512 + f, f < 512, 0)
    tl.store(
        Y + (row * H + h) * 512 + f,
        tl.where(tl.load(L + row) > 0, value * a, 0.0),
        f < 512,
    )


def native_packed_attention(
    q,
    cache,
    indices,
    extra_cache,
    extra_indices,
    sink,
    score_scale,
    output,
    lse_out,
    *,
    block_rows=8,
):
    """One-query-per-row BF16 native attention, including all data conversion."""
    from flash_attn.flash_attn_interface import flash_attn_cuda

    rows, _, heads, _ = q.shape
    main_width = indices.shape[-1]
    extra_width = 0 if extra_indices is None else extra_indices.shape[-1]
    width = main_width + extra_width
    other = cache if extra_cache is None else extra_cache
    other_ids = indices if extra_indices is None else extra_indices
    ids = torch.empty((rows, width), dtype=torch.int32, device=q.device)
    lengths = torch.empty(rows, dtype=torch.int32, device=q.device)
    packed = torch.empty((rows, width, 1, 512), dtype=torch.bfloat16, device=q.device)
    compact_ids[(rows,)](
        indices,
        other_ids,
        ids,
        lengths,
        rows,
        main_width,
        extra_width,
        indices.stride(0),
        other_ids.stride(0),
        cache.shape[0] * cache.shape[1],
        other.shape[0] * other.shape[1],
        triton.next_power_of_2(width),
        num_warps=4,
    )
    gather_kv[(rows, triton.cdiv(width, block_rows))](
        cache,
        other,
        ids,
        lengths,
        packed,
        cache.stride(0),
        other.stride(0),
        cache.shape[1],
        other.shape[1],
        width,
        block_rows,
        num_warps=4,
    )
    # The public wrapper discards the LSE and accepts a BF16-only sink. The
    # native entry returns LSE so that normalization keeps the original FP32 sink.
    raw, lse = flash_attn_cuda.fwd_kvcache(
        q,
        packed,
        packed,
        None,
        None,
        lengths,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        score_scale,
        False,
        -1,
        -1,
        0.0,
        True,
        0,
        None,
    )
    head_stride = lse.stride(1) if lse.shape[1] == heads else lse.stride(2)
    sink_scale[(rows, heads)](
        raw,
        lse,
        sink,
        lengths,
        output,
        lse_out,
        heads,
        raw.stride(0),
        lse.stride(0),
        head_stride,
        512,
        num_warps=4,
    )
    return output, lse_out
