# GitHub tracking issue (template)

Create **one issue** on this fork titled **RotorQuant integration tracking** with the body below, then link PRs to it.

## Title

`[Tracking] RotorQuant KV integration`

## Body

```markdown
## Goal
Integrate RotorQuant packed KV for Qwen hybrid models (`layer_types`, head dims 128/256) with real paged-KV byte reduction and oracle parity tests.

## Non-goals (initial)
- No change to default `kv-cache-dtype` behavior for upstream users.
- No fused kernel requirement for first merge to this fork.

## Acceptance
- `--kv-cache-dtype rotorquant` runs end-to-end on a small hybrid model with documented limitations until packed paged KV is complete.
- CI: `tests/v1/test_rotorquant_kv.py` and optional oracle workflow green.
- Packed schema matches `ROTORQUANT_PACKED_SCHEMA_VERSION` in [qwen-rotor-quantizer](https://github.com/ChiefBoyardee/qwen-rotor-quantizer).

## References
- `docs/rotorquant.md`
- Oracle blueprint: https://github.com/ChiefBoyardee/qwen-rotor-quantizer/blob/main/docs/vllm_integration_blueprint.md
```
