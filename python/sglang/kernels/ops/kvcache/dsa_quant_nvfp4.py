# SPDX-License-Identifier: Apache-2.0
"""GLM sparse MLA rows: 256 E2M1 bytes, 32 E4M3 scales, then 64 BF16 RoPE values."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from sglang.kernels.numerics import e2m1_nibbles_to_f32

NVFP4_DSA_ROW_BYTES = 512 // 2 + 512 // 16 + 64 * 2


@triton.jit
def _encode_e2m1(x, denominator):
    # Multiplying the thresholds preserves exact ties that x / denominator can lose.
    magnitude = tl.abs(x)
    code = (
        (magnitude > denominator * 0.25).to(tl.uint8)
        + (magnitude >= denominator * 0.75).to(tl.uint8)
        + (magnitude > denominator * 1.25).to(tl.uint8)
        + (magnitude >= denominator * 1.75).to(tl.uint8)
        + (magnitude > denominator * 2.5).to(tl.uint8)
        + (magnitude >= denominator * 3.5).to(tl.uint8)
        + (magnitude > denominator * 5.0).to(tl.uint8)
    )
    sign = ((x.to(tl.uint32, bitcast=True) >> 31).to(tl.uint8)) << 3
    return tl.where(denominator > 0, code | sign, 0).to(tl.uint8)


@triton.jit
def _restricted_sf_code(index):
    index = tl.minimum(tl.maximum(index, 0), 50)
    normal = index - 6
    return tl.where(
        index < 6, index + 1, ((normal // 3 + 1) << 3) + 2 * (normal % 3)
    ).to(tl.uint8)


@triton.jit
def _sum16(values, BLOCKS_PER_PROGRAM: tl.constexpr):
    # Explicit RN pair additions fix the reduction order for byte-exact scale selection.
    a, b = tl.split(tl.reshape(values, (BLOCKS_PER_PROGRAM, 8, 2)))
    values = libdevice.add_rn(a, b)
    a, b = tl.split(tl.reshape(values, (BLOCKS_PER_PROGRAM, 4, 2)))
    values = libdevice.add_rn(a, b)
    a, b = tl.split(tl.reshape(values, (BLOCKS_PER_PROGRAM, 2, 2)))
    values = libdevice.add_rn(a, b)
    a, b = tl.split(tl.reshape(values, (BLOCKS_PER_PROGRAM, 1, 2)))
    return tl.reshape(libdevice.add_rn(a, b), (BLOCKS_PER_PROGRAM,))


@triton.jit
def _choose_scale(x, g, BLOCKS_PER_PROGRAM: tl.constexpr):
    target = libdevice.div_rn(tl.max(tl.abs(x), axis=1), libdevice.mul_rn(6.0, g))
    # Search the 51 allowed E4M3 scales. Zero wins ties, then the smaller scale.
    # Above 3/512, SFs follow the normal 1, 1.25, 1.5 mantissa pattern.
    bits = target.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    normal = (
        3 * (exponent - 119)
        + (mantissa > 0).to(tl.int32)
        + (mantissa > 0x200000).to(tl.int32)
        + (mantissa > 0x400000).to(tl.int32)
    )
    small = (target > (1.0 / 512.0)).to(tl.int32) + (target > (2.0 / 512.0)).to(
        tl.int32
    )
    lo = tl.where(target > (3.0 / 512.0), tl.minimum(normal, 51), small)
    best_error = _sum16(libdevice.mul_rn(x, x), BLOCKS_PER_PROGRAM)
    best_code = tl.full((BLOCKS_PER_PROGRAM,), 0, tl.uint8)
    # Minimize block squared error over zero and five neighbors of amax / (6g).
    for offset in tl.static_range(-2, 3):
        sf_code = _restricted_sf_code(lo + offset)
        sf = sf_code.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        denominator = tl.expand_dims(libdevice.mul_rn(sf, g), 1)
        code = _encode_e2m1(x, denominator)
        reconstructed = libdevice.mul_rn(
            libdevice.mul_rn(e2m1_nibbles_to_f32(code.to(tl.int32)), sf[:, None]), g
        )
        error = libdevice.sub_rn(reconstructed, x)
        sse = _sum16(libdevice.mul_rn(error, error), BLOCKS_PER_PROGRAM)
        better = sse < best_error
        best_error = tl.where(better, sse, best_error)
        best_code = tl.where(better, sf_code, best_code)
    return best_code.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _store_rows(
    latent,
    rope,
    rows,
    loc,
    scale,
    capacity,
    LATENT_STRIDE: tl.constexpr,
    ROPE_STRIDE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    slot = tl.load(loc + token).to(tl.int64)
    if (slot < 0) | (slot >= capacity):
        return
    dst = rows + slot * ROW_BYTES
    block = part * BLOCKS + tl.arange(0, BLOCKS)
    offsets = block[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(latent + token * LATENT_STRIDE + offsets).to(tl.float32)
    g = tl.load(scale)
    bound = 6.0 * 448.0 * g
    x = tl.where(x != x, 0.0, tl.maximum(tl.minimum(x, bound), -bound))
    sf = _choose_scale(x, g, BLOCKS)
    codes = _encode_e2m1(x, sf.to(tl.float32)[:, None] * g)
    lo, hi = tl.split(tl.reshape(codes, (BLOCKS, 8, 2)))
    tl.store(dst + block[:, None] * 8 + tl.arange(0, 8)[None, :], lo | (hi << 4))
    tl.store(dst + 256 + block, sf.to(tl.uint8, bitcast=True))
    if part == 0:
        col = tl.arange(0, 64)
        r = tl.load(rope + token * ROPE_STRIDE + col).to(tl.float32)
        r = tl.where(
            r != r,
            0.0,
            tl.maximum(tl.minimum(r, 3.3895313892515355e38), -3.3895313892515355e38),
        )
        tl.store((dst + 288).to(tl.pointer_type(tl.bfloat16)) + col, r)


@triton.jit
def _gather_rows(
    rows,
    loc,
    scale,
    out,
    capacity,
    ROW_BYTES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(loc + token).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    row = rows + tl.where(valid, slot, 0) * ROW_BYTES
    col = tl.arange(0, 512)
    packed = tl.load(row + col // 2, valid, 0).to(tl.int32)
    nibble = (packed >> ((col & 1) * 4)) & 15
    sf = tl.load(row + 256 + col // 16, valid, 0)
    sf = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    dst = out + token * 576
    tl.store(dst + col, e2m1_nibbles_to_f32(nibble) * sf * tl.load(scale))
    r = tl.arange(0, 64)
    tl.store(
        dst + 512 + r,
        tl.load((row + 288).to(tl.pointer_type(tl.bfloat16)) + r, valid, 0),
    )


def _check_rows(cache, loc, scale):
    if (
        cache.dtype != torch.uint8
        or cache.shape[-1] != NVFP4_DSA_ROW_BYTES
        or not cache.is_contiguous()
    ):
        raise ValueError("DSA NVFP4 requires contiguous 416-byte rows")
    if loc.dtype not in (torch.int32, torch.int64) or loc.device != cache.device:
        raise ValueError("locations must be int32 or int64 on the cache device")
    if (
        scale.numel() != 1
        or scale.dtype != torch.float32
        or scale.device != cache.device
    ):
        raise ValueError("expected one FP32 scale on the cache device")
    return cache.view(-1, NVFP4_DSA_ROW_BYTES), loc.flatten().contiguous()


def set_mla_kv_buffer_nvfp4(
    cache: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Scatter one latent and RoPE vector per location. Invalid slots are ignored."""
    rows, loc = _check_rows(cache, loc, scale)
    n = loc.numel()
    for src, dim in ((k_nope, 512), (k_rope, 64)):
        if src.shape not in ((n, 1, dim), (n, dim)) or src.device != rows.device:
            raise ValueError(f"expected {n} vectors of size {dim} on the cache device")
        if src.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError("expected BF16, FP16, or FP32 keys")
    if not n:
        return
    if k_nope.stride(-1) != 1:
        k_nope = k_nope.contiguous()
    if k_rope.stride(-1) != 1:
        k_rope = k_rope.contiguous()
    blocks = 8 if n <= 64 else 32
    _store_rows[(n, 32 // blocks)](
        k_nope,
        k_rope,
        rows,
        loc,
        scale,
        rows.shape[0],
        k_nope.stride(0),
        k_rope.stride(0),
        NVFP4_DSA_ROW_BYTES,
        blocks,
        num_warps=blocks // 8,
    )


def get_mla_kv_buffer_nvfp4(
    cache: torch.Tensor,
    loc: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode only the requested slots to [N, 1, 576]. Invalid slots read as zero."""
    rows, loc = _check_rows(cache, loc, scale)
    if dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn):
        raise ValueError(f"unsupported NVFP4 output dtype: {dtype}")
    out = torch.empty((loc.numel(), 1, 576), device=rows.device, dtype=dtype)
    if loc.numel():
        _gather_rows[(loc.numel(),)](
            rows, loc, scale, out, rows.shape[0], NVFP4_DSA_ROW_BYTES
        )
    return out
