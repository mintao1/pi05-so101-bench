# Results and evidence ledger

No quantitative real-robot benchmark result is published in this initial repository state.

| Claim | Status | Evidence required |
|---|---|---|
| Paired success increases from 40% to 80%+ | Not substantiated by the available local artifacts | Per-trial paired manifest, raw outcomes, reset records, policy/checkpoint hashes, and videos or auditable frame references |
| Prompt condition sensitivity is 0.06 degrees | Not substantiated by the available local artifacts | Matched positive/negative prompt outputs, image/noise pairing, units conversion, checkpoint hash, and per-pair statistics |
| 12 action chunk policies identify an approximately 2-degree jump | Tool support is present; result not yet measured | Recorded chunks, policy timing, joint unit mapping, and generated JSON report |
| 29% frame-label distortion is removed | Not substantiated by the available local artifacts | Independently reviewed frame labels, fold assignments, OOF predictions, and before/after confusion analysis |

Run outputs should be stored outside Git or in a separate data repository with explicit consent and privacy review. Commit only small, non-sensitive manifests and aggregate reports.
