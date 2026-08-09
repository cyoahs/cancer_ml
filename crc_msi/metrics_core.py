from __future__ import annotations

import math
from dataclasses import asdict, dataclass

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
    """Mann-Whitney AUROC with average ranks for tied scores."""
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


def _grouped_rank_curve(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return thresholds, cumulative TP and cumulative FP at score ties."""
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_scores = probabilities[order]
    sorted_y = labels[order]
    last_at_score = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )
    tp = np.cumsum(sorted_y)[last_at_score].astype(np.float64)
    fp = np.cumsum(1 - sorted_y)[last_at_score].astype(np.float64)
    thresholds = sorted_scores[last_at_score]
    return thresholds, tp, fp


def average_precision(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> float:
    """Non-interpolated average precision, grouping identical scores."""
    y, p = _as_arrays(labels, probabilities)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    _, tp, fp = _grouped_rank_curve(y, p)
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, 1)
    recall_increment = np.diff(np.r_[0.0, recall])
    return float(np.sum(recall_increment * precision))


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

    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    # Explicit zero-division convention; this is recorded in the report.
    ppv = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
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
    target_sensitivity: float = 0.95,
) -> float:
    if not 0 < target_sensitivity <= 1:
        raise ValueError("target_sensitivity must be in (0, 1]")
    y, p = _as_arrays(labels, probabilities)
    if y.sum() == 0:
        raise ValueError("positive observations are required")
    candidates = np.unique(np.r_[0.0, np.clip(p, 0.0, 1.0), 1.0])
    feasible: list[tuple[float, float]] = []
    for threshold in candidates:
        metrics = binary_metrics(y, p, float(threshold))
        if metrics.sensitivity + 1e-12 >= target_sensitivity:
            feasible.append((metrics.specificity, float(threshold)))
    if not feasible:
        return 0.0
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
    """Patient-level stratified percentile bootstrap intervals."""
    y, p = _as_arrays(labels, probabilities)
    positive_indices = np.flatnonzero(y == 1)
    negative_indices = np.flatnonzero(y == 0)
    if len(positive_indices) == 0 or len(negative_indices) == 0:
        raise ValueError("stratified bootstrap requires both classes")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")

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
        sampled = np.r_[
            rng.choice(
                positive_indices, size=len(positive_indices), replace=True
            ),
            rng.choice(
                negative_indices, size=len(negative_indices), replace=True
            ),
        ]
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
        if len(distribution) == 0:
            lower = upper = float(point[name])
        else:
            lower, upper = np.quantile(
                distribution, [alpha / 2, 1 - alpha / 2]
            )
        intervals[name] = {
            "value": float(point[name]),
            "lower": float(lower),
            "upper": float(upper),
        }
    return intervals


def paired_bootstrap_difference(
    labels: np.ndarray | list[int],
    probabilities_a: np.ndarray | list[float],
    probabilities_b: np.ndarray | list[float],
    *,
    metric: str = "auroc",
    repetitions: int = 2000,
    seed: int = 2025,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired patient bootstrap for metric(A) minus metric(B)."""
    y, a = _as_arrays(labels, probabilities_a)
    y_b, b = _as_arrays(labels, probabilities_b)
    if not np.array_equal(y, y_b):
        raise ValueError("label arrays differ")
    if metric not in {"auroc", "auprc"}:
        raise ValueError("metric must be 'auroc' or 'auprc'")
    scorer = roc_auc if metric == "auroc" else average_precision
    positive_indices = np.flatnonzero(y == 1)
    negative_indices = np.flatnonzero(y == 0)
    if len(positive_indices) == 0 or len(negative_indices) == 0:
        raise ValueError("paired bootstrap requires both classes")

    point = scorer(y, a) - scorer(y, b)
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(repetitions):
        sampled = np.r_[
            rng.choice(
                positive_indices, size=len(positive_indices), replace=True
            ),
            rng.choice(
                negative_indices, size=len(negative_indices), replace=True
            ),
        ]
        difference = scorer(y[sampled], a[sampled]) - scorer(
            y[sampled], b[sampled]
        )
        if math.isfinite(difference):
            differences.append(float(difference))
    distribution = np.asarray(differences, dtype=np.float64)
    lower, upper = np.quantile(
        distribution, [alpha / 2, 1 - alpha / 2]
    )
    # Two-sided bootstrap sign probability; descriptive, not a permutation test.
    p_two_sided = 2 * min(
        float(np.mean(distribution <= 0)),
        float(np.mean(distribution >= 0)),
    )
    return {
        "value": float(point),
        "lower": float(lower),
        "upper": float(upper),
        "p_two_sided": float(min(p_two_sided, 1.0)),
    }


def calibration_intercept_slope(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    *,
    max_iterations: int = 100,
) -> tuple[float, float]:
    """Estimate calibration intercept and slope on frozen predictions.

    This fits ``logit(y) = intercept + slope * logit(p)`` for descriptive
    assessment only. It does not modify the supplied probabilities.
    """
    y, p = _as_arrays(labels, probabilities)
    if len(np.unique(y)) != 2:
        raise ValueError("calibration assessment requires both classes")
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.asarray([0.0, 1.0], dtype=np.float64)
    for _ in range(max_iterations):
        eta = np.clip(design @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        weights = np.maximum(mu * (1 - mu), 1e-8)
        information = design.T @ (weights[:, None] * design)
        information += np.eye(2) * 1e-8
        score = design.T @ (y - mu)
        step = np.linalg.solve(information, score)
        step = np.clip(step, -5.0, 5.0)
        beta_next = beta + step
        if np.max(np.abs(beta_next - beta)) < 1e-8:
            beta = beta_next
            break
        beta = beta_next
    return float(beta[0]), float(beta[1])


def roc_curve_points(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    y, p = _as_arrays(labels, probabilities)
    _, tp, fp = _grouped_rank_curve(y, p)
    positives = max(int(y.sum()), 1)
    negatives = max(int((y == 0).sum()), 1)
    return np.r_[0.0, fp / negatives], np.r_[0.0, tp / positives]


def precision_recall_curve_points(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    y, p = _as_arrays(labels, probabilities)
    _, tp, fp = _grouped_rank_curve(y, p)
    recall = tp / max(int(y.sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    return np.r_[0.0, recall], np.r_[1.0, precision]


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
