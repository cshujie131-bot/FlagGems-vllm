# SPDX-License-Identifier: Apache-2.0
"""Exchange rank/row axes in contiguous distributed-attention packets.

Both operations copy bytes without arithmetic. Caller-owned buffers remain
separate; the row count is runtime data so changing batches does not compile
a new layout kernel.
"""
import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime


@triton.jit(do_not_specialize=["ROWS", "RANK_ROWS"])
def _rank_row_copy(
    X,
    Y,
    ROWS,
    RANK_ROWS,
    WORLD: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    REVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    width: tl.constexpr = HEADS * DIM
    token = i // (WORLD * width)
    rank = (i // width) % WORLD
    offset = (rank * RANK_ROWS + token) * width + i % width
    mask = i < ROWS * WORLD * width
    if REVERSE:
        value = tl.load(X + i, mask, 0)
        tl.store(Y + offset, value, mask)
    else:
        value = tl.load(X + offset, mask, 0)
        tl.store(Y + i, value, mask)


def rank_row_transpose(x, out, *, reverse=False):
    """Copy [W,R,H,D] to [R,W,H,D], or the reverse, on the current stream."""
    if x.ndim != 4 or out.ndim != 4 or not x.is_contiguous():
        raise ValueError(
            "rank/row transpose requires rank-four buffers and contiguous input"
        )
    if (
        x.device.type == "cpu"
        or x.device != out.device
        or x.dtype != out.dtype
        or (
            x.numel()
            and x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
        )
    ):
        raise ValueError(
            "rank/row transpose requires separate same-device/dtype buffers"
        )
    if x.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.int32,
        torch.uint8,
    ):
        raise ValueError("unsupported rank/row packet dtype")
    rows, world = (x.shape[0], x.shape[1]) if reverse else (x.shape[1], x.shape[0])
    heads, dim = x.shape[2:]
    expected = (world, rows, heads, dim) if reverse else (rows, world, heads, dim)
    if tuple(out.shape) != expected:
        raise ValueError("rank/row transpose output shape does not match")
    rank_rows = rows
    if not out.is_contiguous():
        # A reverse copy may fill a contiguous segment of each rank's packet.
        width = heads * dim
        if (
            not reverse
            or width <= 0
            or out.stride()[1:] != (width, dim, 1)
            or out.stride(0) % width
            or out.stride(0) < rows * width
        ):
            raise ValueError("unsupported rank/row output strides")
        rank_rows = out.stride(0) // width
    if x.numel():
        with runtime.torch_device_fn.device(x.device):
            _rank_row_copy[(triton.cdiv(x.numel(), 4096),)](
                x,
                out,
                rows,
                rank_rows,
                world,
                heads,
                dim,
                reverse,
                4096,
                num_warps=4,
            )
    return out


@triton.jit(do_not_specialize=["ROWS", "VALID_ROWS"])
def _zero_rank_tail(OUT, ROWS, VALID_ROWS, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    rank = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        OUT + (rank * ROWS + VALID_ROWS) * WIDTH + i, 0, i < (ROWS - VALID_ROWS) * WIDTH
    )


def zero_rank_row_tail(packet, valid_rows):
    """Clear the unused suffix of each rank in a contiguous [rank,row,head,dim] packet."""
    if packet.ndim != 4 or not packet.is_contiguous() or packet.device.type == "cpu":
        raise ValueError("expected a contiguous device rank/row packet")
    world, rows, heads, dim = packet.shape
    if not 0 <= valid_rows <= rows:
        raise ValueError("invalid number of received rows")
    count = (rows - valid_rows) * heads * dim
    if world and count:
        with runtime.torch_device_fn.device(packet.device):
            _zero_rank_tail[(triton.cdiv(count, 1024), world)](
                packet,
                rows,
                valid_rows,
                heads * dim,
                1024,
                num_warps=4,
            )
    return packet
