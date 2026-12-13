# pi05-so101-bench

Offline diagnostics and reproducible real-robot ablations for OpenPI / LeRobot / Evo-RLT on SO-101.

This repository provides small analysis tools for comparing action-chunk execution, measuring prompt-condition sensitivity, and probing learned representations. The hardware collection and RECAP rollout sources are documented in [SOURCE_MAP.md](docs/SOURCE_MAP.md); they remain separate from this portable, data-driven toolkit.

## Status and evidence

This is an initial public toolkit release. No benchmark result is claimed by the scripts alone. Reported success rates, condition-sensitivity values, and latency numbers must come from paired runs with archived raw data and configuration. The local material used to prepare this repository contains SO-101 collection/RECAP code and upstream OpenPI, LeRobot, Evo-RL, and Evo-RLT references, but no paired evaluation bundle that substantiates the 40% to 80%+ claim or a 0.06-degree prompt-sensitivity result.

## Install

Python 3.10+ and NumPy are sufficient for the offline diagnostics:

```bash
python -m pip install -e .
```

The commands never open cameras, serial ports, or robot motors.

## Tools

### Compare action chunks

Input NPZ file: `chunks` with shape `[candidate_control_frame, horizon, action_dim]`; every row contains a prediction from the corresponding recorded frame. Optionally include `latency_s` with one measured inference round-trip duration per candidate frame.

```bash
pi05-bench-chunks --input chunks.npz --output reports/chunks.json --fps 30
```

The report compares 12 execution/blending policies over the same recorded control duration and records chunk-boundary jump, velocity/acceleration summaries, stale-action exposure, and latency at the replans each policy uses. It is an offline replay of supplied predictions; it does not issue robot commands.

### Measure prompt sensitivity

Input NPZ file: `positive_actions`, `negative_actions` with equal shape `[paired_scene, step, action_dim]`. Pair only predictions generated from the same image/noise seeds and record those conditions in the experiment manifest.

```bash
pi05-bench-condition --input paired_prompts.npz --output reports/condition.json \
  --degrees-per-unit 1.0
```

The output includes per-pair RMS/max action difference and the converted degree-space summary. `--degrees-per-unit` must match the adapter's action units; the default is a direct degree-valued action space.

### Probe representations

Input NPZ file: `features` and `actions` with equal row counts, plus optional `labels`.

```bash
pi05-bench-representations --input probes.npz --output reports/representations.json
```

The probe computes effective rank, a shuffled-action control, and a deterministic ridge action probe with a held-out split. If episode IDs are supplied, the held-out split is episode-grouped.

### Recompute action normalization

Input NPZ file: `states` and `actions` from the training split, with matching shapes.

```bash
pi05-bench-norm-stats --input train_actions.npz --output reports/norm_stats.json --mode delta
```

The delta mode computes `action - state` before statistics. Validate the emitted fields against the exact OpenPI/LeRobot data adapter in use before training.

### Generate five-fold OOF value scores

Input NPZ file: `features`, scalar `targets`, and `episode_ids` with aligned rows.

```bash
pi05-bench-oof-value --input value_features.npz --output reports/oof.json \
  --predictions reports/oof_predictions.npz --folds 5
```

Episodes are kept intact across folds, and the prediction bundle stores a row-aligned fold assignment. This is a lightweight ridge baseline for auditing cross-fit behavior, not the project's value-network trainer.

## Reproducibility

Keep one manifest per run with model/checkpoint hashes, dataset revision, prompt pair, camera mapping, control rate, action units, chunk settings, random seed, hardware identifiers, operator, and raw artifact paths. Use the protocol in [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md). Do not combine episodes across changed initial conditions when computing paired success rates.

See [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) for a precise boundary between implemented tools, referenced source code, and remaining integration work.

## Safety

Offline diagnostics do not control hardware. Real-robot collection and rollout require verified calibration, device mapping, motion limits, a physical emergency stop, and an operator. Do not use example configuration values as device settings.

## License

Project-authored code is released under the MIT License. Referenced upstream repositories retain their own licenses; see [docs/SOURCE_MAP.md](docs/SOURCE_MAP.md).
