# Upstream PR checklist (RotorQuant)

Use this when proposing changes to [vllm-project/vllm](https://github.com/vllm-project/vllm).

- [ ] Split **plumbing** (config, metadata, docs) from **kernels** (CUDA/Triton/paged layout).
- [ ] Default behavior unchanged when `kv-cache-dtype` is not `rotorquant`.
- [ ] Unit tests for byte accounting / pack round-trip (CPU).
- [ ] Benchmarks: tokens/s and **peak** GPU memory vs FP16/BF16 baseline.
- [ ] Link oracle schema version and parity procedure ([qwen-rotor-quantizer](https://github.com/ChiefBoyardee/qwen-rotor-quantizer)).
- [ ] License headers and **NOTICE** preserved on adapted files.
