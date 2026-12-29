# SPDX-License-Identifier: Apache-2.0
"""Original stable K512 entry and validators used by the V4.1 short Indexer."""
import torch

from flaggems_vllm import runtime


def persistent_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    k: int = 512,
    max_seq_len: int | None = None,
    *,
    stable: bool = False,
) -> None:
    """vLLM-compatible persistent topk decode.

    Args:
        logits:  [num_rows, stride] float32.
        lengths: [num_rows] int32, or [B, next_n] int32 for MTP.
        output:  [num_rows, k] int32 — pre-allocated output buffer.
        workspace: uint8 buffer (required). Used for internal
                   scratch if provided. Enables CUDAGraph compatibility
                   by avoiding internal torch.zeros allocation.
        k:       number of top elements to select. Must be 512/1024/2048.
        max_seq_len: global max seq_len across all rows.
    """
    if stable:
        return _stable_persistent_topk(logits, lengths, output, k, max_seq_len)
    raise ValueError(
        "original Indexer TopK requires the C550 stable full-width K512 path"
    )


def _stable_persistent_topk(logits, lengths, output, k, max_seq_len):
    """Exact score-desc/index-asc selection, returned in logical index order.

    Reuses the bounded packed-key selector below. Length-masked entries never
    enter the result; slots beyond the valid length are -1. No framework state.
    """
    if logits.ndim != 2 or logits.dtype != torch.float32 or not logits.is_cuda:
        raise ValueError("stable topk requires a CUDA-compatible FP32 matrix")
    rows, width = logits.shape
    if k not in (512, 1024, 2048) or output.shape != (rows, k):
        raise ValueError("stable topk requires K512/1024/2048 and [rows,K] output")
    if (
        lengths.numel() != rows
        or lengths.dtype != torch.int32
        or output.dtype != torch.int32
    ):
        raise TypeError("stable topk lengths/output must be aligned INT32 tensors")
    if any(
        x.device != logits.device or not x.is_contiguous()
        for x in (logits, lengths, output)
    ):
        raise ValueError("stable topk operands must be contiguous on one device")
    limit = width if max_seq_len is None else min(width, max_seq_len)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("max_seq_len must be a nonnegative integer")
    if not rows:
        return
    if (
        runtime.device.vendor_name == "metax"
        and torch.cuda.get_device_name(logits.device).replace(" ", "_") == "MetaX_C550"
    ):
        return stable_sparse_topk(logits, lengths, output, k, limit)
    raise ValueError(
        "original Indexer TopK requires the C550 stable full-width K512 path"
    )


def stable_sparse_topk(logits, lengths, output, k, limit):
    rows, width = logits.shape
    if width == 0:
        output.fill_(-1)
        return
    if k == 512 and limit == width:
        from .radix_index_topk import radix_index_topk512

        return radix_index_topk512(logits, lengths, output, long_tiles=False)
    raise ValueError(
        "original Indexer TopK requires the C550 stable full-width K512 path"
    )
