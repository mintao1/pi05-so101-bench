"""Recompute training-split action statistics after absolute/delta conversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compute(states: np.ndarray, actions: np.ndarray, mode: str = "delta") -> dict[str, object]:
    states = np.asarray(states, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    if states.shape != actions.shape or states.ndim < 2 or not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("states/actions must be finite, equal-shaped arrays [rows, action_dim]")
    if mode not in ("delta", "absolute"):
        raise ValueError("mode must be delta or absolute")
    values = actions - states if mode == "delta" else actions
    values = values.reshape(-1, values.shape[-1])
    return {
        "schema": "pi05_so101_bench.action_norm_stats.v1",
        "action_mode": mode,
        "count": int(len(values)),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
        "note": "Compute from training episodes only, then verify the consumer's expected norm-stats schema.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ with states/actions from training split only")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("delta", "absolute"), default="delta")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        stats = compute(data["states"], data["actions"], args.mode)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({"output": args.output, "count": stats["count"], "action_mode": args.mode}))


if __name__ == "__main__":
    main()
