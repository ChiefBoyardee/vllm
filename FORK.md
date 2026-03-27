# Fork policy (ChiefBoyardee/vllm)

This repository is a **GitHub fork** of [vllm-project/vllm](https://github.com/vllm-project/vllm).

## Remotes

- `origin` — this fork (push target for RotorQuant work).
- `upstream` — `https://github.com/vllm-project/vllm.git` (sync from here).

## Branches

- `main` — tracks `upstream/main` via merge or rebase on a regular cadence. Do not force-push shared tracking branches.
- `feature/rotorquant-*` — all RotorQuant integration work lands here first, then merge to `main` when stable.

**Current integration branch:** `feature/rotorquant-integration` (pushed to `origin`).

> If GitHub Issues are disabled on the fork, use [docs/ROTORQUANT_TRACKING_ISSUE.md](docs/ROTORQUANT_TRACKING_ISSUE.md) as the tracking template (or enable Issues in repo settings).

## Design / tracking

- Integration design: [docs/rotorquant.md](docs/rotorquant.md)
- Upstream baseline record: [UPSTREAM_BASELINE.md](UPSTREAM_BASELINE.md)
- Distinctive changes: [CHANGELOG-ROTORQUANT.md](CHANGELOG-ROTORQUANT.md)
- Oracle / packed schema contract: [QwenRotorQuant](https://github.com/ChiefBoyardee/qwen-rotor-quantizer) (`docs/vllm_integration_blueprint.md`)

## Upstream contributions

When behavior is stable, prefer **split PRs** (plumbing vs. kernels) with benchmarks; see [.github/ROTORQUANT_UPSTREAM_CHECKLIST.md](.github/ROTORQUANT_UPSTREAM_CHECKLIST.md).
