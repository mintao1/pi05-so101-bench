# Experiment protocol

## Paired real-robot ablation

1. Freeze the task definition, workspace, object placement, camera placement, robot calibration, control frequency, and reset procedure.
2. Record a start-state vector and verify it is within the predeclared tolerance before every trial. Abort and log a reset failure if it is outside tolerance.
3. Use a randomized, counterbalanced policy order within each paired block. Each policy sees the same initial state and object condition in a pair.
4. Record policy/checkpoint hash, dataset revision, code commit, prompt, chunk policy, server and round-trip timing, action-source labels, intervention events, terminal outcome, and video frame references.
5. Preserve every trial, including failures, timeouts, safety stops, and invalid resets. Define exclusions before opening outcomes and publish an exclusion table.
6. Report paired success difference with a confidence interval and the full 2x2 discordant-pair counts. Also report trial count, completion time, intervention rate, reset failures, and safety stops.

Success rate alone is not evidence that the full training chain caused the change unless all other conditions and data splits are controlled.

## Chunk policy comparison

Record or reconstruct one policy prediction for each candidate control frame and use that same array for every strategy. Save the input NPZ and its SHA-256. Report the 12 strategy metrics, action units, replanning cadence, horizon, and inference latency at selected replans. Offline metrics do not establish closed-loop safety or task success.

## Prompt sensitivity

Generate positive/negative prompt predictions for identical scene frames and identical stochastic seeds. Match rows by scene and seed. Report per-pair action RMS/max difference in the actual actuator unit and normalized action space. Include the prompts, checkpoint hash, and image hashes. Do not label a small difference as condition collapse without a predeclared threshold and a control showing that the policy responds to another meaningful input change.

## Representation probes

Save feature/action arrays with episode IDs. Split by episode before fitting any action probe; never split adjacent frames randomly across train and test. Report seed, split IDs, feature normalization, rank tolerance, probe regularization, and both original and shuffled-control metrics. An effective-rank value alone is not a measure of task competence.

## Norm statistics and value labels

Recompute normalization after any action representation change (including absolute-to-delta conversion) using only the training split. Record the exact keys, mask, and sample count. Keep value-label auditing separate from policy evaluation; report frame-level confusion against independently reviewed labels and episode-level metrics. Any OOF value score must preserve episode groups across folds and save fold assignments and per-fold predictions.
