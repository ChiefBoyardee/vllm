# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU reference quantize+pack (tests / optional tracing); keep math aligned with oracle."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _linear_quantize(
    x: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    levels = (1 << bits) - 1
    xmin = x.amin(dim=-1, keepdim=True)
    xmax = x.amax(dim=-1, keepdim=True)
    scale = (xmax - xmin).clamp_min(1e-8) / levels
    q = torch.round((x - xmin) / scale).clamp(0, levels).to(torch.int32)
    return q, xmin, scale


def _linear_dequantize(
    q: torch.Tensor, xmin: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return q.to(scale.dtype) * scale + xmin


def _to_grade_groups(v_chunks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scalar = torch.zeros_like(v_chunks[..., :1])
    bivector = v_chunks
    return scalar, bivector


def _from_grade_groups(_: torch.Tensor, bivector: torch.Tensor) -> torch.Tensor:
    return bivector


def grade_aware_quantize(
    v_chunks: torch.Tensor, payload_bits: int = 3, residual_bits: int = 1
) -> dict[str, torch.Tensor]:
    scalar, bivector = _to_grade_groups(v_chunks)
    q_scalar, scalar_min, scalar_scale = _linear_quantize(scalar, payload_bits)
    q_biv, biv_min, biv_scale = _linear_quantize(bivector, payload_bits)
    deq_scalar = _linear_dequantize(q_scalar, scalar_min, scalar_scale)
    deq_biv = _linear_dequantize(q_biv, biv_min, biv_scale)
    recon = _from_grade_groups(deq_scalar, deq_biv)
    residual = v_chunks - recon
    q_res_sign = (residual >= 0).to(torch.uint8)
    res_abs = residual.abs()
    q_res_mag, res_min, res_scale = _linear_quantize(res_abs, residual_bits)
    return {
        "q_scalar": q_scalar,
        "scalar_min": scalar_min,
        "scalar_scale": scalar_scale,
        "q_biv": q_biv,
        "biv_min": biv_min,
        "biv_scale": biv_scale,
        "q_res_sign": q_res_sign,
        "q_res_mag": q_res_mag,
        "res_min": res_min,
        "res_scale": res_scale,
    }


def _aligned_nbytes(raw_nbytes: int, align_bytes: int = 16) -> int:
    rem = raw_nbytes % align_bytes
    return raw_nbytes if rem == 0 else raw_nbytes + (align_bytes - rem)


def pack_bits(values: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    if values.dtype not in (torch.int32, torch.int64, torch.uint8):
        raise ValueError("values must be integer tensor")
    flat = values.reshape(-1).to(torch.int64)
    n = int(flat.numel())
    total_bits = n * bits
    n_bytes = (total_bits + 7) // 8
    out = torch.zeros(n_bytes, dtype=torch.uint8, device=values.device)
    bit_pos = 0
    mask = (1 << bits) - 1
    flat_list = flat.cpu().tolist()
    for v_raw in flat_list:
        v = int(v_raw) & mask
        byte_idx = bit_pos // 8
        shift = bit_pos % 8
        out[byte_idx] |= (v << shift) & 0xFF
        spill = (shift + bits) - 8
        if spill > 0 and byte_idx + 1 < n_bytes:
            out[byte_idx + 1] |= (v >> (bits - spill)) & 0xFF
        bit_pos += bits
    return out, n


def pack_bits_aligned(
    values: torch.Tensor, bits: int, align_bytes: int = 16
) -> tuple[torch.Tensor, int, int]:
    packed, n = pack_bits(values, bits)
    raw = int(packed.numel())
    aligned = _aligned_nbytes(raw, align_bytes=align_bytes)
    if aligned == raw:
        return packed, n, raw
    out = torch.zeros(aligned, dtype=torch.uint8, device=packed.device)
    out[:raw] = packed
    return out, n, raw


@dataclass
class _Packed:
    payload_packed: torch.Tensor
    residual_packed: torch.Tensor
    residual_mag_packed: torch.Tensor
    biv_min: torch.Tensor
    biv_scale: torch.Tensor
    res_min: torch.Tensor
    res_scale: torch.Tensor


def pack_quantized_state(
    qstate: dict[str, torch.Tensor],
    *,
    payload_bits: int = 3,
    residual_bits: int = 1,
    align_bytes: int = 16,
) -> _Packed:
    q_biv = qstate["q_biv"].to(torch.int32)
    q_res_sign = qstate["q_res_sign"].to(torch.int32)
    payload_packed, _, _ = pack_bits_aligned(q_biv, payload_bits, align_bytes=align_bytes)
    residual_packed, _, _ = pack_bits_aligned(q_res_sign, residual_bits, align_bytes=align_bytes)
    residual_mag_packed, _, _ = pack_bits_aligned(
        qstate["q_res_mag"].to(torch.int32), residual_bits, align_bytes=align_bytes
    )
    return _Packed(
        payload_packed=payload_packed,
        residual_packed=residual_packed,
        residual_mag_packed=residual_mag_packed,
        biv_min=qstate["biv_min"],
        biv_scale=qstate["biv_scale"],
        res_min=qstate["res_min"],
        res_scale=qstate["res_scale"],
    )


def reshape_kv_to_chunks(kv: torch.Tensor) -> torch.Tensor:
    """[T, Hkv, D] -> [T, Hkv, n_chunks, 3] (D must be divisible by 3)."""
    t, h, d = kv.shape
    n_chunks = d // 3
    if n_chunks * 3 != d:
        raise ValueError(f"head_dim {d} not divisible by 3 for POC chunks")
    return kv[..., : n_chunks * 3].view(t, h, n_chunks, 3)
