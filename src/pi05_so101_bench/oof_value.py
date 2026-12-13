"""Generate episode-grouped out-of-fold ridge value scores from saved features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _folds(groups: np.ndarray, fold_count: int, seed: int) -> list[np.ndarray]:
    if fold_count < 2:
        raise ValueError("folds must be at least 2")
    unique = np.unique(groups)
    if len(unique) < fold_count:
        raise ValueError(f"need at least {fold_count} distinct episodes; found {len(unique)}")
    unique = np.random.default_rng(seed).permutation(unique)
    return [np.asarray(fold) for fold in np.array_split(unique, fold_count)]


def _predict(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, alpha: float) -> np.ndarray:
    mean = x_train.mean(axis=0, keepdims=True)
    scale = x_train.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    x_train = np.concatenate([(x_train - mean) / scale, np.ones((len(x_train), 1))], axis=1)
    x_eval = np.concatenate([(x_eval - mean) / scale, np.ones((len(x_eval), 1))], axis=1)
    if alpha:
        penalty = np.eye(x_train.shape[1]) * alpha
        penalty[-1, -1] = 0
        weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)
    else:
        weights = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
    return x_eval @ weights


def cross_fit(features: np.ndarray, targets: np.ndarray, episode_ids: np.ndarray, folds: int = 5, seed: int = 0, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    groups = np.asarray(episode_ids)
    if x.ndim != 2 or len(x) != len(y) or groups.shape != y.shape:
        raise ValueError("features [rows, dim], targets [rows], and episode_ids [rows] must align")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or alpha < 0 or not np.isfinite(alpha):
        raise ValueError("inputs and non-negative alpha must be finite")
    prediction = np.full(len(y), np.nan, dtype=np.float64)
    fold_assignment = np.full(len(y), -1, dtype=np.int64)
    fold_reports = []
    for fold_index, heldout_groups in enumerate(_folds(groups, folds, seed)):
        valid = np.isin(groups, heldout_groups)
        train, test = np.flatnonzero(~valid), np.flatnonzero(valid)
        prediction[test] = _predict(x[train], y[train], x[test], alpha)
        fold_assignment[test] = fold_index
        residual = prediction[test] - y[test]
        fold_reports.append({
            "fold": fold_index,
            "heldout_episodes": heldout_groups.tolist(),
            "train_rows": int(len(train)),
            "heldout_rows": int(len(test)),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "mae": float(np.mean(np.abs(residual))),
        })
    return prediction, fold_assignment, {
        "schema": "pi05_so101_bench.oof_value.v1",
        "folds": int(folds),
        "unique_episodes": int(len(np.unique(groups))),
        "alpha": float(alpha),
        "seed": int(seed),
        "fold_reports": fold_reports,
        "oof_rmse": float(np.sqrt(np.mean((prediction - y) ** 2))),
        "oof_mae": float(np.mean(np.abs(prediction - y))),
        "note": "This is a feature-level ridge baseline, not a replacement for training or evaluating the value network.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ with features, targets, episode_ids")
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument("--predictions", required=True, help="NPZ output for frame-aligned OOF values")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        prediction, fold_assignment, report = cross_fit(data["features"], data["targets"], data["episode_ids"], args.folds, args.seed, args.alpha)
        targets = data["targets"]
        episode_ids = data["episode_ids"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.predictions, predictions=prediction, targets=targets, episode_ids=episode_ids, fold_assignment=fold_assignment)
    print(json.dumps({"output": args.output, "predictions": args.predictions, "oof_rmse": report["oof_rmse"]}))


if __name__ == "__main__":
    main()
