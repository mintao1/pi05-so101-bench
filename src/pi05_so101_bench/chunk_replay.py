"""Compare offline action-chunk execution and boundary interpolation policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _policy_specs(horizon: int) -> list[dict[str, object]]:
    if horizon < 6:
        raise ValueError("action horizon must be at least 6 to compare the 12-policy suite")
    cadences = sorted(set(np.rint(np.linspace(1, horizon, 6)).astype(int).tolist()))
    specs = [{"name": f"replan_{n}", "cadence": n, "blend": 0} for n in cadences]
    specs += [
        {"name": f"linear_blend_{n}", "cadence": n, "blend": min(n, horizon)}
        for n in cadences
    ]
    return specs


def _rollout(chunks: np.ndarray, spec: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_replans, horizon, action_dim = chunks.shape
    cadence = min(int(spec["cadence"]), horizon)
    blend = min(int(spec["blend"]), cadence, horizon)
    actions: list[np.ndarray] = []
    ages: list[int] = []
    boundaries: list[int] = []
    selected_replans: list[int] = []
    previous_chunk: np.ndarray | None = None

    for start in range(0, n_replans, cadence):
        chunk = chunks[start]
        selected_replans.append(start)
        count = min(cadence, horizon, n_replans - start)
        segment = np.array(chunk[:count], copy=True)
        if previous_chunk is not None and blend:
            for offset in range(min(blend, len(segment))):
                old_idx = min(start - (selected_replans[-2]) + offset, horizon - 1)
                alpha = (offset + 1) / (blend + 1)
                segment[offset] = (1 - alpha) * previous_chunk[old_idx] + alpha * segment[offset]
        if actions:
            boundaries.append(len(actions))
        actions.extend(segment)
        ages.extend(range(len(segment)))
        previous_chunk = chunk

    return (
        np.asarray(actions, dtype=np.float64).reshape(-1, action_dim),
        np.asarray(ages),
        np.asarray(boundaries, dtype=int),
        np.asarray(selected_replans, dtype=int),
    )


def _summarize(actions: np.ndarray, ages: np.ndarray, boundaries: np.ndarray, fps: float, latency_s: np.ndarray | None) -> dict[str, object]:
    delta = np.diff(actions, axis=0)
    norms = np.linalg.norm(delta, axis=1) if len(delta) else np.empty(0)
    boundary_deltas = np.asarray([np.linalg.norm(actions[i] - actions[i - 1]) for i in boundaries])
    velocity = delta * fps
    accel = np.diff(velocity, axis=0) * fps
    return {
        "executed_steps": int(len(actions)),
        "boundary_count": int(len(boundaries)),
        "boundary_jump_rms": float(np.sqrt(np.mean(boundary_deltas**2))) if len(boundary_deltas) else 0.0,
        "boundary_jump_max": float(np.max(boundary_deltas)) if len(boundary_deltas) else 0.0,
        "step_delta_p95": float(np.percentile(norms, 95)) if len(norms) else 0.0,
        "step_delta_max": float(np.max(norms)) if len(norms) else 0.0,
        "velocity_norm_p95": float(np.percentile(np.linalg.norm(velocity, axis=1), 95)) if len(velocity) else 0.0,
        "acceleration_norm_p95": float(np.percentile(np.linalg.norm(accel, axis=1), 95)) if len(accel) else 0.0,
        "mean_action_age_steps": float(np.mean(ages)) if len(ages) else 0.0,
        "inference_latency_p50_s": float(np.percentile(latency_s, 50)) if latency_s is not None and len(latency_s) else None,
        "inference_latency_p95_s": float(np.percentile(latency_s, 95)) if latency_s is not None and len(latency_s) else None,
    }


def compare(chunks: np.ndarray, latency_s: np.ndarray | None = None, fps: float = 30.0) -> dict[str, object]:
    chunks = np.asarray(chunks, dtype=np.float64)
    if chunks.ndim != 3 or min(chunks.shape) < 1 or not np.isfinite(chunks).all():
        raise ValueError("chunks must be a finite [replan, horizon, action_dim] array")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if latency_s is not None:
        latency_s = np.asarray(latency_s, dtype=np.float64)
        if latency_s.shape != (chunks.shape[0],) or not np.isfinite(latency_s).all() or np.any(latency_s < 0):
            raise ValueError("latency_s must be finite, non-negative, and one value per replan")

    specs = _policy_specs(chunks.shape[1])
    results = []
    for spec in specs:
        actions, ages, boundaries, selected_replans = _rollout(chunks, spec)
        selected_latency = latency_s[selected_replans] if latency_s is not None else None
        results.append({**spec, **_summarize(actions, ages, boundaries, fps, selected_latency)})
    return {
        "schema": "pi05_so101_bench.chunk_replay.v1",
        "input_shape": list(chunks.shape),
        "action_dim": int(chunks.shape[-1]),
        "units": "input action units; declare in run manifest",
        "control_fps": float(fps),
        "policies": results,
        "note": "Offline sequence metrics only; no robot control or closed-loop success inference.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ containing chunks and optional per-replan latency_s")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        report = compare(data["chunks"], data["latency_s"] if "latency_s" in data else None, args.fps)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": args.output, "policy_count": len(report["policies"])}))


if __name__ == "__main__":
    main()
