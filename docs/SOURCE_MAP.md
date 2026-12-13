# Source map and reuse plan

This repository is a small analysis layer, not a copy of the upstream model or the full LeRobot checkout. The implementation below is newly authored against explicit array inputs. Hardware and training code remain at their existing source locations and are linked here for traceability.

## Local source material reviewed

| Topic | Reference file(s) | Use in this project |
|---|---|---|
| SO-101 SFT and RECAP operation | `peter-private-agi-robotics/README.md`, `scripts/record_sft.sh`, `scripts/recap_rollout.sh`, `config/recap_client.macos.json` | Workflow background only. Do not copy machine-specific device paths, calibration, or service addresses into this public repository. |
| Remote rollout, takeover, and recording | `peter-private-agi-robotics/lerobot_my/my_server/recap/{client.py,controller.py,remote_policy.py,recorder.py,takeover.py}` | Establishes event/action provenance and asynchronous inference behavior for experiment design. |
| Replay and action chunk inspection | `peter-private-agi-robotics/lerobot_my/my_server/{open_loop.py,open_loop_recording.py,replay_episode.py}` | Informs the offline chunk replay input/output contract. |
| Camera alignment and RLT probing | `peter-private-agi-robotics/lerobot_my/my_server/recap/{recorder.py,rlt_probe.py,rlt_transport.py}` | Informs paired observations, frame IDs, timing, and representation probe context. |
| RECAP data preparation | `peter-private-agi-robotics/lerobot_my/my_server/recap/{upload_filter.py,episode_review.py,ONLINE_GUIDE.md}` | Informs episode integrity and label provenance fields. |
| LeRobot start-state capture and recording | `peter-private-agi-robotics/lerobot_my/src/lerobot/common/recording_start_state.py`, `recording_poses/record_insert.sh` | Workflow reference for repeatable start-state capture. |
| OpenPI training/inference | `robotics_resources/repos/openpi/` | Upstream reference for policy/checkpoint and normalization metadata. No OpenPI source is vendored here. |
| LeRobot policies and data format | `robotics_resources/repos/lerobot/` | Upstream reference for dataset and policy conventions. No LeRobot source is vendored here. |
| Evo-RL / Evo-RLT | `robotics_resources/repos/Evo-RL/`, `robotics_resources/repos/Evo-RLT/` | Reference for RL-token and chunk actor-critic methods. No Evo-RLT source is vendored here. |
| RECAP / RLT background | `robotics_resources/papers_zh/`, `robotics_resources/prs/` | Literature and implementation context; cite the upstream paper/PR when reporting method details. |

## Planned and implemented files

- `src/pi05_so101_bench/chunk_replay.py`: 12 offline chunk execution/blending variants, motion metrics, and optional inference-latency summaries.
- `src/pi05_so101_bench/condition_sensitivity.py`: same-scene positive/negative prompt action comparison.
- `src/pi05_so101_bench/representation_probe.py`: effective rank, shuffled controls, and held-out action prediction probe.
- `src/pi05_so101_bench/normalization.py`: absolute/delta action statistics from a caller-supplied training split.
- `src/pi05_so101_bench/oof_value.py`: episode-grouped five-fold ridge OOF scores for value-feature audits.
- `docs/EXPERIMENT_PROTOCOL.md`: paired real-robot protocol and result-claim requirements.
- `docs/RESULTS.md`: evidence ledger; values remain unreported until raw run artifacts are supplied.

## Deliberately not included

No private calibration JSON, serial port assignments, camera indices, service endpoints, model weights, robot recordings, or copied upstream source trees are included. Existing code documents collection and RECAP rollout, but the source material reviewed here does not contain a complete paired benchmark artifact for the claimed success-rate change.
