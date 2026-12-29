"""Bit-preserving pack and unpack of fixed-shape decode fields and optional per-token scales."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_packet(
    H,
    L,
    I,
    S,
    P,
    NH: tl.constexpr,
    NL: tl.constexpr,
    NI: tl.constexpr,
    WITH_SCALE: tl.constexpr,
    UNPACK: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    rank = tl.program_id(1)
    packet = P + rank * (NH + NL + NI + (NI if WITH_SCALE else 0))
    if pid < triton.cdiv(NH, TILE):
        ix = pid * TILE + tl.arange(0, TILE)
        if UNPACK:
            x = tl.load(packet + ix, ix < NH, 0)
            tl.store(H + rank * NH + ix, x, ix < NH)
        else:
            x = tl.load(H + ix, ix < NH, 0)
            tl.store(packet + ix, x, ix < NH)
    elif pid < triton.cdiv(NH, TILE) + triton.cdiv(NL, TILE):
        ix = (pid - triton.cdiv(NH, TILE)) * TILE + tl.arange(0, TILE)
        if UNPACK:
            x = tl.load(packet + NH + ix, ix < NL, 0)
            tl.store(L + rank * NL + ix, x, ix < NL)
        else:
            x = tl.load(L + ix, ix < NL, 0)
            tl.store(packet + NH + ix, x, ix < NL)
    else:
        ix = (pid - triton.cdiv(NH, TILE) - triton.cdiv(NL, TILE)) * TILE + tl.arange(
            0, TILE
        )
        if UNPACK:
            x = tl.load(packet + NH + NL + ix, ix < NI, 0)
            tl.store(I + rank * NI + ix, x, ix < NI)
            if WITH_SCALE:
                scale_bits = tl.load(packet + NH + NL + NI + ix, ix < NI, 0)
                tl.store(S + rank * NI + ix, scale_bits, ix < NI)
        else:
            x = tl.load(I + ix, ix < NI, 0)
            tl.store(packet + NH + NL + ix, x, ix < NI)
            if WITH_SCALE:
                scale_bits = tl.load(S + ix, ix < NI, 0)
                tl.store(packet + NH + NL + NI + ix, scale_bits, ix < NI)


def pack_fields(hidden, logits, ids, *, scale=None):
    fields = (hidden, logits, ids)
    h, l, i = (field.view(torch.int32) for field in fields)
    nh, nl, ni = (field.numel() for field in (h, l, i))
    tile = 256
    blocks = sum(triton.cdiv(n, tile) for n in (nh, nl, ni))
    if scale is not None and (
        hidden.dtype != torch.int8
        or scale.dtype != torch.float32
        or scale.device != hidden.device
        or scale.shape != (ids.numel(), 1)
        or not scale.is_contiguous()
    ):
        raise ValueError("expected per-token contiguous FP32 scales for INT8 transport")
    scale_bits = None if scale is None else scale.view(torch.int32)
    packed = i.new_empty(nh + nl + ni + (ni if scale is not None else 0))
    _copy_packet[(blocks, 1)](
        h,
        l,
        i,
        scale_bits,
        packed,
        nh,
        nl,
        ni,
        scale is not None,
        False,
        tile,
        num_warps=4,
    )
    return packed.view(torch.uint8)


def unpack_fields(gathered, hidden, logits, ids, ranks, *, scale=None):
    fields = (hidden, logits, ids)
    nh, nl, ni = (field.numel() * field.element_size() // 4 for field in fields)
    outputs = [
        field.new_empty((ranks * field.shape[0], *field.shape[1:])) for field in fields
    ]
    oh, ol, oi = (field.view(torch.int32) for field in outputs)
    tile = 256
    blocks = sum(triton.cdiv(n, tile) for n in (nh, nl, ni))
    out_scale = None if scale is None else scale.new_empty((ranks * ids.numel(), 1))
    scale_bits = None if out_scale is None else out_scale.view(torch.int32)
    _copy_packet[(blocks, ranks)](
        oh,
        ol,
        oi,
        scale_bits,
        gathered.view(torch.int32),
        nh,
        nl,
        ni,
        scale is not None,
        True,
        tile,
        num_warps=4,
    )
    return (
        outputs[0],
        outputs[1],
        [outputs[2]] if out_scale is None else [out_scale, outputs[2]],
    )
