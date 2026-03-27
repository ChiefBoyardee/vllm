# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Byte accounting for RotorQuant-packed KV state.

Must stay aligned with the oracle schema in QwenRotorQuant
(``ROTORQUANT_PACKED_SCHEMA_VERSION``).
"""

from __future__ import annotations

import math

import torch

# Keep in sync with ``rotorquant.schema.ROTORQUANT_PACKED_SCHEMA_VERSION`` in
# https://github.com/ChiefBoyardee/qwen-rotor-quantizer
ROTORQUANT_PACKED_SCHEMA_VERSION = "0.1.0"

_DEFAULT_PAYLOAD_BITS = 3
_DEFAULT_RESIDUAL_BITS = 1
_DEFAULT_ALIGN = 16


def _aligned_nbytes(raw: int, align_bytes: int) -> int:
    rem = raw % align_bytes
    return raw if rem == 0 else raw + (align_bytes - rem)


def _pack_bits_byte_len(num_elements: int, bits: int) -> int:
    total_bits = num_elements * bits
    return (total_bits + 7) // 8


def estimate_fp16_kv_bytes(
    num_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    elem_nbytes: int = 2,
) -> int:
    """FP16/BF16 K+V row storage for ``num_tokens`` (both K and V)."""
    row = num_kv_heads * head_dim * elem_nbytes
    return num_tokens * row * 2


def estimate_packed_rotorquant_bytes(
    num_tokens: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    n_chunks: int | None = None,
    payload_bits: int = _DEFAULT_PAYLOAD_BITS,
    residual_bits: int = _DEFAULT_RESIDUAL_BITS,
    align_bytes: int = _DEFAULT_ALIGN,
) -> int:
    """
    Approximate packed payload + residual bitstreams + per-row scales.

    Mirrors the POC layout: grade-aware quant on ``(n_chunks, 3)`` bivector
    chunks per KV head row, shared min/scale tensors.
    """
    if n_chunks is None:
        n_chunks = max(1, head_dim // 3)
    # Per token, per KV head: bivector shaped (n_chunks, 3)
    tensor_shape = (num_tokens, num_kv_heads, n_chunks, 3)
    nel = math.prod(tensor_shape)

    payload_n = _aligned_nbytes(_pack_bits_byte_len(nel, payload_bits), align_bytes)
    res_sign_n = _aligned_nbytes(_pack_bits_byte_len(nel, residual_bits), align_bytes)
    res_mag_n = _aligned_nbytes(_pack_bits_byte_len(nel, residual_bits), align_bytes)

    # qstate side channels (fp): biv_min/scale, res_min/scale per quant row
    scale_elems = num_tokens * num_kv_heads * n_chunks
    scale_bytes = 4 * scale_elems * 4  # four float tensors, float32

    return int(payload_n + res_sign_n + res_mag_n + scale_bytes)


def pack_dummy_kv_preview(kv_f16: torch.Tensor) -> dict[str, int | float]:
    """Dev-only: run a tiny quant+pack on a K or V slice; returns byte stats."""
    from vllm.rotorquant._quantize_cpu import (
        grade_aware_quantize,
        pack_quantized_state,
        reshape_kv_to_chunks,
    )

    if kv_f16.dim() == 3 and kv_f16.size(-1) % 3 == 0:
        chunks = reshape_kv_to_chunks(kv_f16)
    else:
        chunks = kv_f16
    q = grade_aware_quantize(chunks)
    packed = pack_quantized_state(q)
    raw = kv_f16.numel() * kv_f16.element_size()
    packed_total = (
        int(packed.payload_packed.numel())
        + int(packed.residual_packed.numel())
        + int(packed.residual_mag_packed.numel())
        + packed.biv_min.numel() * packed.biv_min.element_size()
        + packed.biv_scale.numel() * packed.biv_scale.element_size()
        + packed.res_min.numel() * packed.res_min.element_size()
        + packed.res_scale.numel() * packed.res_scale.element_size()
    )
    return {
        "raw_bytes": raw,
        "packed_bytes": packed_total,
        "ratio": raw / max(1, packed_total),
    }
