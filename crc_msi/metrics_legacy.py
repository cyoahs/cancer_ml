from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class BinaryMetrics:
    n: int
    positives: int
    negatives: int
    auroc: float
    auprc: float
    brier: float
    threshold: float
    sensitivity: float
    specificity: float
    ppv: float
    npv: float
    f1: float
    balanced_accuracy: float
    accuracy: float
    tp: int
    fp: int
    tn: int
    fn: int


def _as_arrays(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(y) != len(p):
        raise ValueError("labels and probabilities must have equal length")
    if len(y) == 0:
        raise ValueError("at least one observation is required")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("labels must be binary")
    if not np.all(np.isfinite(p)):
        raise ValueError("probabilities must be finite")
    return y, p


def roc_auc(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> float:
    y, p = _as_arrays(labels, probabilities)
    positive_count = int(y.sum())
    negative_count = len(y) - positive_count
    if positive_count == 0 or negative_count == 0:
        return float("nan")

    order = np.argsort(p, kind="mergesort")
    sorted_scores = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    start = 0
    while start < len(p):
        end = start + 1
        while end < len(p) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
        start = end
    rank_sum = ranks[y == 1].sum()
    return float(
        (rank_sum - positive_count * (positive_count + 1) / 2)
        / (positive_count * negative_count)
    )


def average_precision(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> float:
    y, p = _as_arrays(labels, probabilities)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    sorted_y = y[order]
    cumulative_tp = np.cumsum(sorted_y)
    precision = cumulative_tp / np.arange(1, len(y) + 1)
    return float(precision[sorted_y == 1].sum() / positives)


def binary_metrics(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    threshold: float,
) -> BinaryMetrics:
    y, p = _as_arrays(labels, probabilities)
    predicted = (p >= threshold).astype(np.int64)
    tp = int(np.sum((predicted == 1) & (y == 1)))
    fp = int(np.sum((predicted == 1) & (y == 0)))
    tn = int(np.sum((predicted == 0) & (y == 0)))
    fn = int(np.sum((predicted == 0) & (y == 1)))

    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    balanced = (sensitivity + specificity) / 2
    return BinaryMetrics(
        n=len(y),
        positives=int(y.sum()),
        negatives=int(len(y) - y.sum()),
        auroc=roc_auc(y, p),
        auprc=average_precision(y, p),
        brier=float(np.mean((p - y) ** 2)),
        threshold=float(threshold),
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        ppv=float(ppv),
        npv=float(npv),
        f1=float(f1),
        balanced_accuracy=float(balanced),
        accuracy=float((tp + tn) / len(y)),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def threshold_at_sensitivity(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    target_sensitivity: float = 0.90,
) -> float:
    if not 0 < target_sensitivity <= 1:
        raise ValueError("target_sensitivity must be in (0, 1]")
    y, p = _as_arrays(labels, probabilities)
    if y.sum() == 0:
        raise ValueError("positive observations are required")
    candidates = np.unique(
        np.concatenate(
            [
                np.asarray([0.0, 1.0]),
                np.clip(p, 0.0, 1.0),
            ]
        )
    )
    feasible: list[tuple[float, float]] = []
    for threshold in candidates:
        metrics = binary_metrics(y, p, float(threshold))
        if metrics.sensitivity + 1e-12 >= target_sensitivity:
            feasible.append((metrics.specificity, float(threshold)))
    if not feasible:
        return 0.0
    # Highest specificity first; use the highest threshold as a deterministic tie
    # breaker because it minimises unnecessary positive calls.
    return max(feasible, key=lambda item: (item[0], item[1]))[1]


def bootstrap_intervals(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    threshold: float,
    *,
    repetitions: int = 2000,
    seed: int = 2025,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    y, p = _as_arrays(labels, probabilities)
    positive_indices = np.flatnonzero(y == 1)
    negative_indices = np.flatnonzero(y == 0)
    if len(positive_indices) == 0 or len(negative_indices) == 0:
        raise ValueError("stratified bootstrap requires both classes")
    rng = np.random.default_rng(seed)
    names = (
        "auroc",
        "auprc",
        "brier",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "f1",
        "balanced_accuracy",
        "accuracy",
    )
    values: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(repetitions):
        sampled_positive = rng.choice(
            positive_indices, size=len(positive_indices), replace=True
        )
        sampled_negative = rng.choice(
            negative_indices, size=len(negative_indices), replace=True
        )
        sampled = np.concatenate([sampled_positive, sampled_negative])
        rng.shuffle(sampled)
        metrics = asdict(binary_metrics(y[sampled], p[sampled], threshold))
        for name in names:
            value = float(metrics[name])
            if math.isfinite(value):
                values[name].append(value)

    point = asdict(binary_metrics(y, p, threshold))
    intervals: dict[str, dict[str, float]] = {}
    for name in names:
        distribution = np.asarray(values[name], dtype=np.float64)
        intervals[name] = {
            "value": float(point[name]),
            "lower": (
                float(np.quantile(distribution, alpha / 2))
                if len(distribution)
                else float("nan")
            ),
            "upper": (
                float(np.quantile(distribution, 1 - alpha / 2))
                if len(distribution)
                else float("nan")
            ),
        }
    return intervals


def roc_curve_points(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    y, p = _as_arrays(labels, probabilities)
    thresholds = np.concatenate(
        [[np.inf], np.sort(np.unique(p))[::-1], [-np.inf]]
    )
    tpr: list[float] = []
    fpr: list[float] = []
    positives = max(int(y.sum()), 1)
    negatives = max(int((y == 0).sum()), 1)
    for threshold in thresholds:
        prediction = p >= threshold
        tpr.append(float(np.sum(prediction & (y == 1)) / positives))
        fpr.append(float(np.sum(prediction & (y == 0)) / negatives))
    return np.asarray(fpr), np.asarray(tpr)


def precision_recall_curve_points(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    y, p = _as_arrays(labels, probabilities)
    order = np.argsort(-p, kind="mergesort")
    sorted_y = y[order]
    tp = np.cumsum(sorted_y)
    fp = np.cumsum(1 - sorted_y)
    recall = tp / max(int(y.sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    return np.concatenate([[0.0], recall]), np.concatenate([[1.0], precision])


def calibration_bins(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, p = _as_arrays(labels, probabilities)
    edges = np.linspace(0, 1, bins + 1)
    assignments = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    mean_probability: list[float] = []
    observed_fraction: list[float] = []
    counts: list[int] = []
    for index in range(bins):
        mask = assignments == index
        if not np.any(mask):
            continue
        mean_probability.append(float(p[mask].mean()))
        observed_fraction.append(float(y[mask].mean()))
        counts.append(int(mask.sum()))
    return (
        np.asarray(mean_probability),
        np.asarray(observed_fraction),
        np.asarray(counts),
    )
