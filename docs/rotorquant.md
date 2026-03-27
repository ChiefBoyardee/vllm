# RotorQuant (experimental) in this fork

RotorQuant targets **KV cache compression** for **Qwen-style hybrid** models (`layer_types`: `full_attention` vs `linear_attention`, head dims **128 / 256**).

## Status

- `CacheDType` value **`rotorquant`** is accepted for `--kv-cache-dtype`.
- **Physical** paged KV allocation remains the **model activation dtype** (FP16/BF16). Logical packed storage and fused attention reads are **not** complete in this branch; see `CHANGELOG-ROTORQUANT.md`.
- **Per-layer metadata** (`layer_type`, `kv_head_dim`) is exposed on `ModelConfig` and attached to `Attention` when `kv-cache-dtype=rotorquant`.

## Flags / env

- **`VLLM_ROTORQUANT_TRACE=1`** — debug logging of estimated FP16 vs packed byte counts per attention layer (integration plumbing).

## Layout (contract)

Packed payload + residual + scale tensors follow the oracle described in the reference repo blueprint:

- <https://github.com/ChiefBoyardee/qwen-rotor-quantizer/blob/main/docs/vllm_integration_blueprint.md>

Schema version string: `vllm.rotorquant.accounting.ROTORQUANT_PACKED_SCHEMA_VERSION` (kept in sync with the oracle package).

## Tests

- `tests/v1/test_rotorquant_kv.py` — accounting / pack smoke tests (CPU).

## Related

- Module: `vllm/rotorquant/`
- Optional CI cross-check: `.github/workflows/rotorquant-oracle.yml`
