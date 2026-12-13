"""Measure action changes between matched positive/negative prompt predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(positive: np.ndarray, negative: np.ndarray, degrees_per_unit: float) -> dict[str, object]:
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    if positive.shape != negative.shape or positive.ndim < 2 or not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise ValueError("positive_actions and negative_actions must be finite, equal-shaped paired arrays")
    if not np.isfinite(degrees_per_unit) or degrees_per_unit <= 0:
        raise ValueError("degrees_per_unit must be positive and finite")
    difference = positive - negative
    pair_rms = np.sqrt(np.mean(difference**2, axis=tuple(range(1, difference.ndim))))
    pair_max = np.max(np.abs(difference), axis=tuple(range(1, difference.ndim)))
    converted = pair_rms * degrees_per_unit
    return {
        "schema": "pi05_so101_bench.condition_sensitivity.v1",
        "paired_scene_count": int(positive.shape[0]),
        "action_shape_per_scene": list(positive.shape[1:]),
        "degrees_per_unit": float(degrees_per_unit),
        "per_pair_rms_action_delta": pair_rms.tolist(),
        "per_pair_max_abs_action_delta": pair_max.tolist(),
        "summary": {
            "rms_delta_mean_degrees": float(np.mean(converted)),
            "rms_delta_median_degrees": float(np.median(converted)),
            "rms_delta_p95_degrees": float(np.percentile(converted, 95)),
            "max_abs_delta_degrees": float(np.max(pair_max) * degrees_per_unit),
        },
        "interpretation": "A small action difference is a sensitivity observation, not by itself proof of condition collapse.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ with positive_actions and negative_actions")
    parser.add_argument("--output", required=True)
    parser.add_argument("--degrees-per-unit", type=float, default=1.0)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        report = analyze(data["positive_actions"], data["negative_actions"], args.degrees_per_unit)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": args.output, "paired_scene_count": report["paired_scene_count"]}))


if __name__ == "__main__":
    main()
