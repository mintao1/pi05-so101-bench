"""Compute effective rank, a shuffled control, and a held-out ridge action probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def effective_rank(features: np.ndarray) -> float:
    centered = features - np.mean(features, axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    probabilities = singular_values**2
    total = float(np.sum(probabilities))
    if total <= np.finfo(np.float64).eps:
        return 0.0
    probabilities = probabilities[probabilities > np.finfo(np.float64).eps * total] / total
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def _split(n: int, episode_ids: np.ndarray | None, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    if episode_ids is not None:
        episode_ids = np.asarray(episode_ids)
        if episode_ids.shape != (n,):
            raise ValueError("episode_ids must contain one ID per row")
        groups = np.unique(episode_ids)
        if len(groups) >= 2:
            groups = rng.permutation(groups)
            heldout_groups = groups[: max(1, int(np.ceil(0.2 * len(groups))))]
            test_mask = np.isin(episode_ids, heldout_groups)
            if test_mask.all() or not test_mask.any():
                raise ValueError("episode-group split left an empty train or held-out partition")
            return np.flatnonzero(~test_mask), np.flatnonzero(test_mask), "episode_group"
    order = rng.permutation(n)
    test_count = max(1, int(np.ceil(0.2 * n)))
    if n - test_count < 2:
        raise ValueError("at least four rows are required for the held-out action probe")
    return order[test_count:], order[:test_count], "row_random_fallback"


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> np.ndarray:
    mean = np.mean(x_train, axis=0, keepdims=True)
    scale = np.std(x_train, axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale
    x_train = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
    x_test = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=1)
    penalty = np.eye(x_train.shape[1]) * alpha
    penalty[-1, -1] = 0.0
    if alpha > 0:
        weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)
    else:
        weights = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
    return x_test @ weights


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, object]:
    error = prediction - target
    denom = float(np.sum((target - np.mean(target, axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - float(np.sum(error**2)) / denom if denom > 1e-12 else 0.0
    return {"heldout_r2": r2, "heldout_rmse": float(np.sqrt(np.mean(error**2)))}


def analyze(features: np.ndarray, actions: np.ndarray, episode_ids: np.ndarray | None = None, seed: int = 0, alpha: float = 1.0) -> dict[str, object]:
    features = np.asarray(features, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    if features.ndim != 2 or actions.ndim < 2 or len(features) != len(actions):
        raise ValueError("features must be [rows, feature_dim], actions must share the row count")
    actions = actions.reshape(len(actions), -1)
    if len(features) < 4 or not np.isfinite(features).all() or not np.isfinite(actions).all():
        raise ValueError("features/actions must be finite and contain at least four rows")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and non-negative")
    train, test, split_method = _split(len(features), episode_ids, seed)
    rng = np.random.default_rng(seed + 1)
    prediction = _fit_predict(features[train], actions[train], features[test], alpha)
    shuffled_actions = np.array(actions[train], copy=True)
    rng.shuffle(shuffled_actions, axis=0)
    shuffled_prediction = _fit_predict(features[train], shuffled_actions, features[test], alpha)
    return {
        "schema": "pi05_so101_bench.representation_probe.v1",
        "rows": int(len(features)),
        "feature_dim": int(features.shape[1]),
        "action_dim": int(actions.shape[1]),
        "effective_rank": effective_rank(features),
        "split_method": split_method,
        "seed": int(seed),
        "train_rows": int(len(train)),
        "heldout_rows": int(len(test)),
        "action_probe": _metrics(prediction, actions[test]),
        "shuffled_action_control": _metrics(shuffled_prediction, actions[test]),
        "note": "Split by episode when at least two episode IDs are supplied; otherwise random row split can leak temporal neighbors.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="NPZ with features, actions, and optional episode_ids")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        report = analyze(data["features"], data["actions"], data["episode_ids"] if "episode_ids" in data else None, args.seed, args.alpha)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": args.output, "effective_rank": report["effective_rank"], "probe": report["action_probe"]}))


if __name__ == "__main__":
    main()
