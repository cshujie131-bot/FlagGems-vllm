# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gather active V4.1 FP8 pages, including BF16 rotary data, into a caller buffer."""

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime


@triton.jit(do_not_specialize=["ACTIVE_PAGES", "OUTPUT_OFFSET"])
def _expand_pages(
    cache,
    table,
    lengths,
    output,
    page_stride: tl.constexpr,
    table_columns: tl.constexpr,
    table_stride: tl.constexpr,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    ACTIVE_PAGES,
    OUTPUT_OFFSET,
    BLOCK_ROWS: tl.constexpr,
):
    req = tl.program_id(0)
    col = tl.program_id(1)
    page_rows = tl.program_id(2) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    features = tl.arange(0, 512)
    logical = col * PAGE_SIZE + page_rows
    limit = tl.cdiv(tl.load(lengths + req), 64 // PAGE_SIZE)
    page = tl.load(table + req * table_stride + col, col < table_columns, other=-1)
    valid = (page >= 0) & (page < num_pages) & (logical < limit)
    page = tl.where((page >= 0) & (page < num_pages), page, 0)
    base = cache + page.to(tl.int64) * page_stride
    data = base + page_rows[:, None] * 576
    fp8 = tl.load(
        data + features[None, :], valid[:, None] & (features[None, :] < 448), 0
    )
    scale_bits = tl.load(
        base + PAGE_SIZE * 576 + page_rows[:, None] * 8 + features[None, :] // 64,
        valid[:, None] & (features[None, :] < 448),
        127,
    )
    scale = (scale_bits.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    val = (fp8.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale).to(tl.bfloat16)
    rope = (data + 448).to(tl.pointer_type(tl.bfloat16))
    rv = tl.load(
        rope + (features[None, :] - 448),
        valid[:, None] & (features[None, :] >= 448),
        0.0,
    )
    out = tl.where(features[None, :] < 448, val, rv)
    tl.store(
        output
        + (
            (
                OUTPUT_OFFSET
                + req.to(tl.int64) * ACTIVE_PAGES * PAGE_SIZE
                + logical[:, None]
            )
            * 512
            + features[None, :]
        ),
        out,
    )


def expand_v41_pages(cache, table, lengths, output, pages, offset=0):
    """Decode 64-token SWA or 32/64-row compressed pages.

    lengths counts uncompressed tokens. Only this request's logical span
    is written. The caller owns the BF16 workspace and stream ordering.
    """
    if cache.ndim != 4 or cache.shape[1] not in (32, 64) or cache.shape[2:] != (1, 584):
        raise ValueError("expected packed [pages, 32 or 64, 1, 584] cache")
    rows = cache.shape[1]
    if (
        cache.dtype != torch.uint8
        or cache.stride(0) < rows * 584
        or cache.stride(1) != 584
        or cache.stride(-1) != 1
        or cache.stride(0) % 2
        or cache.storage_offset() % 2
    ):
        raise ValueError("invalid V4.1 page layout")
    if (
        table.ndim != 2
        or table.shape[0] != 1
        or table.stride(1) != 1
        or lengths.numel() != 1
        or lengths.dtype not in (torch.int32, torch.int64)
        or table.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected a single integer page table and sequence length")
    if (
        type(pages) is not int
        or type(offset) is not int
        or pages < 0
        or offset < 0
        or output.ndim != 3
        or output.shape[1:] != (1, 512)
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or offset + pages * rows > output.shape[0]
    ):
        raise ValueError("invalid page range or BF16 output buffer")
    if cache.device.type == "cpu" or any(
        t.device != cache.device for t in (table, lengths, output)
    ):
        raise ValueError("all tensors must be on the same accelerator")
    if pages:
        with runtime.torch_device_fn.device(cache.device):
            _expand_pages[(1, pages, rows // 8)](
                cache,
                table,
                lengths,
                output,
                cache.stride(0),
                table.shape[1],
                table.stride(0),
                cache.shape[0],
                rows,
                pages,
                offset,
                8,
                num_warps=4,
            )
    return output
