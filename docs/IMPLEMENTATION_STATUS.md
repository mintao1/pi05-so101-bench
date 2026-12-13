# Implementation status

## Included in this repository

- Portable, offline diagnostics that accept NPZ arrays and write JSON/NPZ reports.
- Recomputed action statistics for absolute or state-relative (delta) actions.
- Episode-grouped five-fold ridge OOF scores as a lightweight value-feature audit baseline.
- Protocol and evidence-ledger templates for paired real-robot experiments.

## Available in the referenced local sources

- SO-101 SFT data collection and fixed-start-state checks.
- Asynchronous remote-policy RECAP rollout, human takeover, action/event recording, and RLT inference probing.
- OpenPI, LeRobot, Evo-RL, and Evo-RLT model/training code.
- Evo-RLT source includes a configurable RL-token output LayerNorm and 0.5 reference dropout in its actor. This repository does not claim to have authored or independently validated those upstream features.

## Still required for an end-to-end release

- A model-specific OpenPI SFT/LoRA training recipe pinned to an exact source revision and tested data adapter; a dropout value alone is not an implementation.
- A schema-compatible norm-stats exporter wired to that OpenPI adapter. The included JSON summary is an audit artifact and must be converted/validated for the runtime schema.
- Integration of neural value-model OOF predictions with episode/frame labels. Included OOF ridge code is a baseline, not a production value-network implementation.
- Same-initial-state randomized hardware trials for SFT / ACT / RECAP / RLT, plus raw logs, paired outcomes, and unedited videos.
- Independent review of any frame-label distortion percentage and publication of the review protocol.

These pieces must be completed before describing this repository as a complete training reproduction or publishing success-rate improvements. Hardware execution should happen only on a correctly calibrated setup with an operator present.
