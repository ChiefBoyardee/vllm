# RotorQuant fork changelog

All entries describe **divergences** from `upstream/vllm` for RotorQuant integration.

## Unreleased

- Add experimental `rotorquant` `kv-cache-dtype` (physical KV still model dtype; packed path in progress).
- Add `vllm.rotorquant` accounting helpers and `tests/v1/test_rotorquant_kv.py`.
- Add `ModelConfig.get_rotorquant_layer_meta` and `Attention.rotorquant_layer_meta`.
- Map `rotorquant` → `float16`/`bfloat16` for attention backend selection (`v1/attention/selector.py`).
- Optional `VLLM_ROTORQUANT_TRACE` byte-estimate logging.
