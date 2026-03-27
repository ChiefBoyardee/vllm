# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.rotorquant.accounting import (
    ROTORQUANT_PACKED_SCHEMA_VERSION,
    estimate_fp16_kv_bytes,
    estimate_packed_rotorquant_bytes,
    pack_dummy_kv_preview,
)


def test_schema_version_is_nonempty():
    assert len(ROTORQUANT_PACKED_SCHEMA_VERSION) >= 3


def test_analytic_estimates_positive():
    t, h, d = 4, 8, 128
    assert estimate_fp16_kv_bytes(t, h, d) > 0
    assert estimate_packed_rotorquant_bytes(t, h, d, n_chunks=d // 3) > 0


def test_pack_dummy_kv_preview_roundtrip_shape():
    kv = torch.randn(2, 4, 128, dtype=torch.float32)
    stats = pack_dummy_kv_preview(kv)
    assert stats["raw_bytes"] == 2 * 4 * 128 * 4
    assert stats["packed_bytes"] > 0
    assert stats["packed_bytes"] < stats["raw_bytes"]
