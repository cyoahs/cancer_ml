from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPTIMIZED = ROOT / "artifacts" / "tcga_crc_msi_optimized"
DEFAULT_LEGACY = ROOT / "artifacts" / "tcga_crc_msi"
OPTIMIZER_SOURCE = ROOT / "tools" / "run_model_optimization.py"
MODEL_NAMES = ("mean_pool_logistic", "gated_attention_mil")
EXPECTED_SPLITS = {
    "modeling_oof": 225,
    "calibration_holdout": 56,
    "predefined_test": 142,
}
EXPECTED_POSITIVES = {
    "modeling_oof": 34,
    "calibration_holdout": 8,
    "predefined_test": 21,
}
METRIC_KEYS = (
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
PAIRED_KEYS = (
    "auroc",
    "auprc",
    "brier",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "f1",
)
COUNT_KEYS = ("n", "positives", "negatives", "tp", "fp", "tn", "fn")
FLOAT_TOLERANCE = 1e-8


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, condition: bool, detail: Any) -> None:
        self.checks.append(
            {
                "name": name,
                "status": "PASS" if condition else "FAIL",
                "detail": detail,
            }
        )

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [item for item in self.checks if item["status"] == "FAIL"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def optional_float(value: str) -> float | None:
    return float(value) if value.strip() else None


def optional_int(value: str) -> int | None:
    return int(value) if value.strip() else None


def parse_predictions(path: Path) -> dict[str, dict[str, Any]]:
    parsed: dict[str, dict[str, Any]] = {}
    for raw in read_csv(path):
        patient_id = raw["patient_id"]
        if patient_id in parsed:
            raise ValueError(f"Duplicate patient in {path}: {patient_id}")
        parsed[patient_id] = {
            "patient_id": patient_id,
            "split": raw["split"],
            "label": int(raw["label"]),
            "outer_fold": optional_int(raw["outer_fold"]),
            "logit": float(raw["logit"]),
            "probability": float(raw["probability"]),
            "probability_role": raw["probability_role"],
            "threshold": optional_float(raw["threshold"]),
            "prediction": optional_int(raw["prediction"]),
        }
    return parsed


def parse_fold_manifest(path: Path) -> dict[str, dict[str, int]]:
    parsed: dict[str, dict[str, int]] = {}
    for raw in read_csv(path):
        patient_id = raw["patient_id"]
        if patient_id in parsed:
            raise ValueError(f"Duplicate patient in fold manifest: {path}")
        parsed[patient_id] = {
            "label": int(raw["label"]),
            "outer_fold": int(raw["outer_fold"]),
        }
    return parsed


def parse_development_split(path: Path) -> dict[str, dict[str, Any]]:
    parsed: dict[str, dict[str, Any]] = {}
    for raw in read_csv(path):
        patient_id = raw["patient_id"]
        if patient_id in parsed:
            raise ValueError(f"Duplicate patient in development split: {path}")
        parsed[patient_id] = {
            "label": int(raw["label"]),
            "role": raw["role"],
        }
    return parsed


def as_arrays(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("Invalid metric arrays")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("Labels must be binary")
    if not np.all(np.isfinite(p)):
        raise ValueError("Probabilities must be finite")
    return y, p


def roc_auc(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> float:
    y, p = as_arrays(labels, probabilities)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC requires both classes")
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
    rank_sum = float(ranks[y == 1].sum())
    return (
        rank_sum - positives * (positives + 1) / 2
    ) / (positives * negatives)


def average_precision(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
) -> float:
    y, p = as_arrays(labels, probabilities)
    positives = int(y.sum())
    if positives == 0:
        raise ValueError("AUPRC requires positives")
    order = np.argsort(-p, kind="mergesort")
    sorted_scores = p[order]
    sorted_labels = y[order]
    last_at_score = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )
    true_positives = np.cumsum(sorted_labels)[last_at_score]
    false_positives = np.cumsum(1 - sorted_labels)[last_at_score]
    recall = true_positives / positives
    precision = true_positives / np.maximum(
        true_positives + false_positives, 1
    )
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def binary_metrics(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    threshold: float,
) -> dict[str, float | int]:
    y, p = as_arrays(labels, probabilities)
    predicted = (p >= threshold).astype(np.int64)
    tp = int(np.sum((predicted == 1) & (y == 1)))
    fp = int(np.sum((predicted == 1) & (y == 0)))
    tn = int(np.sum((predicted == 0) & (y == 0)))
    fn = int(np.sum((predicted == 0) & (y == 1)))
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "auroc": float(roc_auc(y, p)),
        "auprc": float(average_precision(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        "accuracy": float((tp + tn) / len(y)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def threshold_at_sensitivity(
    labels: np.ndarray | list[int],
    probabilities: np.ndarray | list[float],
    target_sensitivity: float,
) -> float:
    if not 0 < target_sensitivity <= 1:
        raise ValueError("Target sensitivity must be in (0, 1]")
    y, p = as_arrays(labels, probabilities)
    if int(y.sum()) == 0:
        raise ValueError("Threshold selection requires positives")
    candidates = np.unique(np.r_[0.0, np.clip(p, 0.0, 1.0), 1.0])
    feasible: list[tuple[float, float]] = []
    for threshold in candidates:
        metrics = binary_metrics(y, p, float(threshold))
        if (
            float(metrics["sensitivity"]) + 1e-12
            >= target_sensitivity
        ):
            feasible.append(
                (float(metrics["specificity"]), float(threshold))
            )
    if not feasible:
        return 0.0
    return max(feasible, key=lambda item: (item[0], item[1]))[1]


def close_enough(actual: float, expected: float) -> bool:
    return math.isfinite(actual) and abs(actual - expected) <= FLOAT_TOLERANCE


def compare_metric_payloads(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> tuple[bool, dict[str, dict[str, Any]]]:
    differences: dict[str, dict[str, Any]] = {}
    valid = True
    for key in (*COUNT_KEYS, *METRIC_KEYS, "threshold"):
        observed = actual[key]
        reported = expected[key]
        if key in COUNT_KEYS:
            matches = int(observed) == int(reported)
        else:
            matches = close_enough(float(observed), float(reported))
        if not matches:
            valid = False
            differences[key] = {
                "recomputed": observed,
                "reported": reported,
            }
    return valid, differences


def aligned_test_arrays(
    legacy: dict[str, dict[str, Any]],
    optimized: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    legacy_ids = {
        patient_id
        for patient_id, row in legacy.items()
        if row["split"] == "predefined_test"
    }
    optimized_ids = {
        patient_id
        for patient_id, row in optimized.items()
        if row["split"] == "predefined_test"
    }
    if legacy_ids != optimized_ids:
        raise ValueError("Legacy and optimized TEST patient IDs differ")
    patient_ids = sorted(legacy_ids)
    labels = np.asarray(
        [legacy[patient_id]["label"] for patient_id in patient_ids],
        dtype=np.int64,
    )
    if any(
        optimized[patient_id]["label"] != legacy[patient_id]["label"]
        for patient_id in patient_ids
    ):
        raise ValueError("Legacy and optimized TEST labels differ")
    return {
        "patient_ids": patient_ids,
        "labels": labels,
        "legacy_probability": np.asarray(
            [legacy[patient_id]["probability"] for patient_id in patient_ids],
            dtype=np.float64,
        ),
        "optimized_probability": np.asarray(
            [
                optimized[patient_id]["probability"]
                for patient_id in patient_ids
            ],
            dtype=np.float64,
        ),
        "legacy_threshold": unique_threshold(
            [legacy[patient_id] for patient_id in patient_ids]
        ),
        "optimized_threshold": unique_threshold(
            [optimized[patient_id] for patient_id in patient_ids]
        ),
    }


def aligned_calibration_arrays(
    legacy: dict[str, dict[str, Any]],
    optimized: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    legacy_ids = {
        patient_id
        for patient_id, row in legacy.items()
        if row["split"] == "calibration_holdout"
    }
    optimized_ids = {
        patient_id
        for patient_id, row in optimized.items()
        if row["split"] == "calibration_holdout"
    }
    if legacy_ids != optimized_ids:
        raise ValueError("Legacy and optimized calibration patient IDs differ")
    patient_ids = sorted(legacy_ids)
    labels = np.asarray(
        [legacy[patient_id]["label"] for patient_id in patient_ids],
        dtype=np.int64,
    )
    if any(
        optimized[patient_id]["label"] != legacy[patient_id]["label"]
        for patient_id in patient_ids
    ):
        raise ValueError("Legacy and optimized calibration labels differ")
    return {
        "patient_ids": patient_ids,
        "labels": labels,
        "legacy_probability": np.asarray(
            [legacy[patient_id]["probability"] for patient_id in patient_ids],
            dtype=np.float64,
        ),
        "optimized_probability": np.asarray(
            [
                optimized[patient_id]["probability"]
                for patient_id in patient_ids
            ],
            dtype=np.float64,
        ),
    }


def unique_threshold(rows: list[dict[str, Any]]) -> float:
    values = {
        float(row["threshold"])
        for row in rows
        if row["threshold"] is not None
    }
    if len(values) != 1:
        raise ValueError(f"Expected one frozen threshold, found {values}")
    return values.pop()


def metric_scorers(
    threshold: float,
) -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    def threshold_metric(name: str) -> Callable[[np.ndarray, np.ndarray], float]:
        return lambda y, p: float(binary_metrics(y, p, threshold)[name])

    return {
        "auroc": lambda y, p: float(roc_auc(y, p)),
        "auprc": lambda y, p: float(average_precision(y, p)),
        "brier": lambda y, p: float(np.mean((p - y) ** 2)),
        "accuracy": threshold_metric("accuracy"),
        "balanced_accuracy": threshold_metric("balanced_accuracy"),
        "sensitivity": threshold_metric("sensitivity"),
        "specificity": threshold_metric("specificity"),
        "f1": threshold_metric("f1"),
    }


def paired_stratified_bootstrap(
    labels: np.ndarray,
    legacy_probability: np.ndarray,
    optimized_probability: np.ndarray,
    legacy_threshold: float,
    optimized_threshold: float,
    *,
    repetitions: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    positive_indices = np.flatnonzero(labels == 1)
    negative_indices = np.flatnonzero(labels == 0)
    if not len(positive_indices) or not len(negative_indices):
        raise ValueError("Stratified bootstrap requires both classes")
    legacy_point = binary_metrics(
        labels, legacy_probability, legacy_threshold
    )
    optimized_point = binary_metrics(
        labels, optimized_probability, optimized_threshold
    )
    point: dict[str, float] = {}
    distributions: dict[str, np.ndarray] = {
        name: np.empty(repetitions, dtype=np.float64)
        for name in PAIRED_KEYS
    }
    for name in PAIRED_KEYS:
        point[name] = float(optimized_point[name] - legacy_point[name])

    rng = np.random.default_rng(seed)
    for repeat in range(repetitions):
        sampled = np.r_[
            rng.choice(
                positive_indices,
                size=len(positive_indices),
                replace=True,
            ),
            rng.choice(
                negative_indices,
                size=len(negative_indices),
                replace=True,
            ),
        ]
        sampled_labels = labels[sampled]
        legacy_sample = binary_metrics(
            sampled_labels,
            legacy_probability[sampled],
            legacy_threshold,
        )
        optimized_sample = binary_metrics(
            sampled_labels,
            optimized_probability[sampled],
            optimized_threshold,
        )
        for name in PAIRED_KEYS:
            distributions[name][repeat] = float(
                optimized_sample[name] - legacy_sample[name]
            )

    result: dict[str, dict[str, float]] = {}
    for name in PAIRED_KEYS:
        values = distributions[name]
        lower, upper = np.quantile(
            values, [alpha / 2, 1 - alpha / 2]
        )
        p_sign = 2 * min(
            float(np.mean(values <= 0)),
            float(np.mean(values >= 0)),
        )
        result[name] = {
            "value": float(point[name]),
            "lower": float(lower),
            "upper": float(upper),
            "p_two_sided_sign_probability": float(min(p_sign, 1.0)),
        }
    return result


def exact_mcnemar(
    labels: np.ndarray,
    legacy_probability: np.ndarray,
    optimized_probability: np.ndarray,
    legacy_threshold: float,
    optimized_threshold: float,
) -> dict[str, Any]:
    legacy_correct = (
        (legacy_probability >= legacy_threshold).astype(np.int64) == labels
    )
    optimized_correct = (
        (optimized_probability >= optimized_threshold).astype(np.int64)
        == labels
    )
    legacy_correct_optimized_wrong = int(
        np.sum(legacy_correct & ~optimized_correct)
    )
    legacy_wrong_optimized_correct = int(
        np.sum(~legacy_correct & optimized_correct)
    )
    discordant = (
        legacy_correct_optimized_wrong + legacy_wrong_optimized_correct
    )
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, value)
            for value in range(
                min(
                    legacy_correct_optimized_wrong,
                    legacy_wrong_optimized_correct,
                )
                + 1
            )
        ) / (2**discordant)
        p_value = min(1.0, 2 * tail)
    return {
        "legacy_correct_optimized_wrong": (
            legacy_correct_optimized_wrong
        ),
        "legacy_wrong_optimized_correct": (
            legacy_wrong_optimized_correct
        ),
        "discordant_pairs": discordant,
        "p_two_sided_exact": float(p_value),
        "method": (
            "exact two-sided McNemar test using the conditional "
            "Binomial(n_discordant, 0.5) distribution"
        ),
    }


def result_by_model(experiment: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result = {item["model"]: item for item in experiment["results"]}
    if set(result) != set(MODEL_NAMES):
        raise ValueError(f"Unexpected result models: {sorted(result)}")
    return result


def candidate_score_is_modeling_only(
    candidate: dict[str, Any],
    *,
    fold_count: int,
) -> bool:
    if set(candidate) != {"config", "score", "elapsed_seconds"}:
        return False
    score = candidate["score"]
    allowed_score_keys = {
        "auprc",
        "auroc",
        "worst_fold_auprc",
        "mean_fold_auprc",
        "folds",
    }
    if set(score) != allowed_score_keys:
        return False
    folds = score["folds"]
    if len(folds) != fold_count:
        return False
    allowed_fold_keys = {
        "outer_fold",
        "training_patients",
        "validation_patients",
        "positives",
        "auprc",
        "auroc",
    }
    if any(set(fold) != allowed_fold_keys for fold in folds):
        return False
    if sorted(int(fold["outer_fold"]) for fold in folds) != list(
        range(fold_count)
    ):
        return False
    if sum(int(fold["validation_patients"]) for fold in folds) != 225:
        return False
    if sum(int(fold["positives"]) for fold in folds) != 34:
        return False
    return all(
        int(fold["training_patients"])
        + int(fold["validation_patients"])
        == 225
        for fold in folds
    )


def inspect_search_source(path: Path) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    run_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    )
    search_calls: list[dict[str, Any]] = []
    test_load_lines: list[int] = []
    for node in ast.walk(run_node):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "search":
            bag_argument = (
                node.args[1].id
                if len(node.args) > 1 and isinstance(node.args[1], ast.Name)
                else None
            )
            search_calls.append(
                {"line": int(node.lineno), "bag_argument": bag_argument}
            )
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "load_feature_bags"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "test"
        ):
            test_load_lines.append(int(node.lineno))

    search_function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "search"
    )
    search_names = {
        node.id for node in ast.walk(search_function) if isinstance(node, ast.Name)
    }
    source_valid = (
        len(search_calls) == 3
        and all(item["bag_argument"] == "modeling" for item in search_calls)
        and len(test_load_lines) == 1
        and max(item["line"] for item in search_calls) < test_load_lines[0]
        and "calibration" not in search_names
        and "test" not in search_names
    )
    return {
        "source": str(path.relative_to(ROOT)),
        "source_sha256": sha256(path),
        "search_calls": search_calls,
        "test_feature_load_lines": test_load_lines,
        "search_function_references_calibration": "calibration" in search_names,
        "search_function_references_test": "test" in search_names,
        "valid": source_valid,
    }


def validate_prediction_semantics(
    audit: Audit,
    *,
    run_name: str,
    model_name: str,
    predictions: dict[str, dict[str, Any]],
    development: dict[str, dict[str, Any]],
    fold_manifest: dict[str, dict[str, int]],
) -> dict[str, Any]:
    split_counts = Counter(row["split"] for row in predictions.values())
    split_positives = Counter()
    for row in predictions.values():
        split_positives[row["split"]] += row["label"]
    audit.check(
        f"{run_name}/{model_name}/patient_and_split_counts",
        len(predictions) == 423 and dict(split_counts) == EXPECTED_SPLITS,
        {
            "patients": len(predictions),
            "split_counts": dict(split_counts),
        },
    )
    audit.check(
        f"{run_name}/{model_name}/split_positive_counts",
        all(
            split_positives[split] == expected
            for split, expected in EXPECTED_POSITIVES.items()
        ),
        dict(split_positives),
    )
    finite_probabilities = all(
        math.isfinite(row["probability"])
        and 0 <= row["probability"] <= 1
        and math.isfinite(row["logit"])
        for row in predictions.values()
    )
    audit.check(
        f"{run_name}/{model_name}/finite_predictions",
        finite_probabilities,
        "all logits finite and probabilities in [0, 1]",
    )

    modeling = [
        row
        for row in predictions.values()
        if row["split"] == "modeling_oof"
    ]
    calibration_and_test = [
        row
        for row in predictions.values()
        if row["split"] != "modeling_oof"
    ]
    oof_valid = all(
        row["outer_fold"] is not None
        and row["probability_role"] == "uncalibrated_sigmoid"
        and row["threshold"] is None
        and row["prediction"] is None
        for row in modeling
    )
    frozen_valid = all(
        row["outer_fold"] is None
        and row["probability_role"] == "platt_calibrated"
        and row["threshold"] is not None
        and row["prediction"]
        == int(row["probability"] >= float(row["threshold"]))
        for row in calibration_and_test
    )
    audit.check(
        f"{run_name}/{model_name}/oof_semantics",
        oof_valid,
        "225 modeling rows are uncalibrated OOF predictions without threshold",
    )
    audit.check(
        f"{run_name}/{model_name}/frozen_prediction_semantics",
        frozen_valid,
        "calibration and TEST use calibrated probabilities and a frozen threshold",
    )

    modeling_ids = {row["patient_id"] for row in modeling}
    expected_modeling_ids = {
        patient_id
        for patient_id, row in development.items()
        if row["role"] == "modeling"
    }
    calibration_ids = {
        row["patient_id"]
        for row in calibration_and_test
        if row["split"] == "calibration_holdout"
    }
    expected_calibration_ids = {
        patient_id
        for patient_id, row in development.items()
        if row["role"] == "calibration_holdout"
    }
    audit.check(
        f"{run_name}/{model_name}/development_roles_match",
        modeling_ids == expected_modeling_ids
        and calibration_ids == expected_calibration_ids,
        {
            "modeling_ids": len(modeling_ids),
            "calibration_ids": len(calibration_ids),
        },
    )

    fold_matches = (
        set(fold_manifest) == modeling_ids
        and all(
            fold_manifest[patient_id]["label"]
            == predictions[patient_id]["label"]
            and fold_manifest[patient_id]["outer_fold"]
            == predictions[patient_id]["outer_fold"]
            for patient_id in modeling_ids
        )
    )
    fold_counts = Counter(
        row["outer_fold"] for row in fold_manifest.values()
    )
    audit.check(
        f"{run_name}/{model_name}/oof_complete_once",
        fold_matches
        and sorted(fold_counts) == [0, 1, 2, 3, 4]
        and sum(fold_counts.values()) == 225,
        {
            "fold_counts": {
                str(key): value for key, value in sorted(fold_counts.items())
            },
            "manifest_patients": len(fold_manifest),
        },
    )
    return {
        "patients": len(predictions),
        "split_counts": dict(split_counts),
        "split_positives": dict(split_positives),
        "outer_fold_counts": {
            str(key): value for key, value in sorted(fold_counts.items())
        },
    }


def format_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# 模型优化独立验证",
        "",
        f"- 验证时间：{payload['generated_at']}",
        f"- 总体状态：**{payload['status']}**",
        (
            f"- 分层配对 bootstrap：{payload['methodology']['bootstrap_repetitions']}"
            f" 次，随机种子 {payload['methodology']['bootstrap_seed']}"
        ),
        "- 差值方向：优化模型 − 旧模型；Brier 差值小于 0 表示改善。",
        "",
        "## 数据、OOF 与搜索隔离",
        "",
        "- 新旧 development split 文件逐字节一致："
        f"`{payload['sample_integrity']['development_split_sha256']}`。",
        "- 两次实验均为 423 名患者：modeling OOF 225、calibration 56、TEST 142。",
        "- modeling OOF 每名患者恰好出现一次，五折均完整，OOF 行不带阈值或分类结果。",
        "- 搜索记录声明 calibration 未参与候选选择、搜索阶段未加载 TEST；独立源码 AST 检查确认三次搜索调用的样本参数均为 `modeling`，TEST 在搜索调用之后才加载。",
        "- 旧 TEST 已经被查看，因此优化后 TEST 结果属于 post-hoc 探索性比较，不是全新盲法验证。",
        "",
        "## TEST 独立复算与配对比较",
        "",
    ]
    test_heading = lines.index("## TEST 独立复算与配对比较")
    mil_score_audit = payload["search_isolation"]["score_naming_audit"][
        "gated_attention_mil"
    ]
    lines[test_heading:test_heading] = [
        (
            "- 审计提示：MIL 候选搜索分数与最终 refit OOF 分数不是同一次估计，"
            "不能共用含糊的 score 名称。候选/最终 AUPRC 分别为 "
            f"{mil_score_audit['candidate_search_score']['auprc']:.4f}/"
            f"{mil_score_audit['final_refit_oof_score']['auprc']:.4f}；"
            "差异来自最终 OOF refit/evaluation 使用了不同的确定性随机种子，"
            "不代表搜索使用了 calibration 或 TEST。"
        ),
        "",
    ]
    metric_labels = {
        "auroc": "AUROC",
        "auprc": "AUPRC",
        "brier": "Brier",
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "sensitivity": "Sensitivity",
        "specificity": "Specificity",
        "f1": "F1",
    }
    model_labels = {
        "mean_pool_logistic": "均值池化逻辑回归",
        "gated_attention_mil": "门控注意力 MIL",
    }
    for model_name in MODEL_NAMES:
        model = payload["models"][model_name]
        lines.extend(
            [
                f"### {model_labels[model_name]}",
                "",
                (
                    f"- 旧阈值：{model['thresholds']['legacy']:.10f}"
                    f"（目标 calibration sensitivity "
                    f"{model['thresholds']['legacy_target_sensitivity']:.3f}）"
                ),
                (
                    f"- 优化阈值：{model['thresholds']['optimized']:.10f}"
                    f"（目标 calibration sensitivity "
                    f"{model['thresholds']['optimized_target_sensitivity']:.3f}）"
                ),
                "",
                "| 指标 | 旧模型 | 优化模型 | 差值（95% CI） |",
                "|---|---:|---:|---:|",
            ]
        )
        for key in PAIRED_KEYS:
            legacy_value = model["test_metrics"]["legacy"][key]
            optimized_value = model["test_metrics"]["optimized"][key]
            delta = model["paired_bootstrap_delta_optimized_minus_legacy"][key]
            lines.append(
                f"| {metric_labels[key]} | {legacy_value:.4f} | "
                f"{optimized_value:.4f} | {delta['value']:+.4f} "
                f"({delta['lower']:+.4f}, {delta['upper']:+.4f}) |"
            )
        old = model["test_metrics"]["legacy"]
        new = model["test_metrics"]["optimized"]
        mcnemar = model["mcnemar_accuracy"]
        lines.extend(
            [
                "",
                "| 版本 | TP | FP | TN | FN |",
                "|---|---:|---:|---:|---:|",
                f"| 旧模型 | {old['tp']} | {old['fp']} | {old['tn']} | {old['fn']} |",
                f"| 优化模型 | {new['tp']} | {new['fp']} | {new['tn']} | {new['fn']} |",
                "",
                (
                    "- Accuracy McNemar：旧对新错 "
                    f"{mcnemar['legacy_correct_optimized_wrong']} 例，"
                    "旧错新对 "
                    f"{mcnemar['legacy_wrong_optimized_correct']} 例，"
                    f"精确双侧 p={mcnemar['p_two_sided_exact']:.6f}。"
                ),
                "",
            ]
        )
        lines.extend(
            [
                "#### 同一目标敏感度的 policy-matched 对照",
                "",
                (
                    "两边阈值均用各自 calibration 概率按同一个目标敏感度重新计算；"
                    "因此不再混合 0.95 与 0.875 两种目标策略。"
                ),
                "",
                (
                    "| 目标 calibration sensitivity | 旧阈值 | 优化阈值 | "
                    "旧 Accuracy | 优化 Accuracy | ΔAccuracy（95% CI） | "
                    "ΔBalanced accuracy（95% CI） | McNemar p |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for policy_key in ("target_0_875", "target_0_95"):
            policy = model["policy_matched_comparisons"][policy_key]
            accuracy_delta = policy[
                "paired_bootstrap_delta_optimized_minus_legacy"
            ]["accuracy"]
            balanced_delta = policy[
                "paired_bootstrap_delta_optimized_minus_legacy"
            ]["balanced_accuracy"]
            lines.append(
                f"| {policy['target_sensitivity']:.3f} | "
                f"{policy['thresholds']['legacy']:.6f} | "
                f"{policy['thresholds']['optimized']:.6f} | "
                f"{policy['test_metrics']['legacy']['accuracy']:.4f} | "
                f"{policy['test_metrics']['optimized']['accuracy']:.4f} | "
                f"{accuracy_delta['value']:+.4f} "
                f"({accuracy_delta['lower']:+.4f}, "
                f"{accuracy_delta['upper']:+.4f}) | "
                f"{balanced_delta['value']:+.4f} "
                f"({balanced_delta['lower']:+.4f}, "
                f"{balanced_delta['upper']:+.4f}) | "
                f"{policy['mcnemar_accuracy']['p_two_sided_exact']:.6f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## 阈值策略混杂",
            "",
            (
                "上述 Accuracy、Sensitivity、Specificity、Balanced accuracy 和 F1 "
                "均使用每次实验各自在 calibration holdout 上冻结的阈值。旧实验目标灵敏度为 "
                "0.95，优化实验主工作点为 0.875，因此这些差值同时包含模型变化与工作点策略变化，"
                "不能归因于模型参数本身。上面的 policy-matched 对照分别把两边统一到 0.875 "
                "和 0.95 目标；AUROC、AUPRC 与 Brier 本身不依赖分类阈值。"
            ),
            "",
            "## 复算范围",
            "",
            (
                "验证器直接读取两次实验的患者级 CSV，按 patient_id 配对，独立复算 TEST "
                "的 AUROC、AUPRC、Brier、Sensitivity、Specificity、PPV、NPV、F1、"
                "Balanced accuracy、Accuracy 及 TP/FP/TN/FN，并与各自 results.json "
                "及 experiment_results.json 核对。"
            ),
            "",
            "## 文件",
            "",
            "- 机器可读验证结果：`optimization_validation.json`",
            "- 验证脚本：`tools/validate_model_optimization.py`",
            "",
        ]
    )
    return "\n".join(lines)


def run_validation(
    optimized_dir: Path,
    legacy_dir: Path,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    audit = Audit()
    required = [
        optimized_dir / "experiment_results.json",
        optimized_dir / "run_metadata.json",
        optimized_dir / "hyperparameter_search.json",
        optimized_dir / "optimization_comparison.json",
        optimized_dir / "development_split.csv",
        legacy_dir / "experiment_results.json",
        legacy_dir / "run_metadata.json",
        legacy_dir / "development_split.csv",
        OPTIMIZER_SOURCE,
    ]
    for root in (legacy_dir, optimized_dir):
        for model_name in MODEL_NAMES:
            required.extend(
                [
                    root / model_name / "patient_predictions.csv",
                    root / model_name / "modeling_outer_folds.csv",
                    root / model_name / "results.json",
                ]
            )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing validation inputs:\n" + "\n".join(missing))

    optimized_experiment = read_json(
        optimized_dir / "experiment_results.json"
    )
    legacy_experiment = read_json(legacy_dir / "experiment_results.json")
    optimized_results = result_by_model(optimized_experiment)
    legacy_results = result_by_model(legacy_experiment)
    search_payload = read_json(optimized_dir / "hyperparameter_search.json")
    existing_comparison = read_json(
        optimized_dir / "optimization_comparison.json"
    )
    optimized_development = parse_development_split(
        optimized_dir / "development_split.csv"
    )
    legacy_development = parse_development_split(
        legacy_dir / "development_split.csv"
    )

    development_hash = sha256(optimized_dir / "development_split.csv")
    legacy_development_hash = sha256(legacy_dir / "development_split.csv")
    audit.check(
        "development_split_identical",
        optimized_development == legacy_development
        and development_hash == legacy_development_hash,
        {
            "optimized_sha256": development_hash,
            "legacy_sha256": legacy_development_hash,
            "patients": len(optimized_development),
            "role_counts": dict(
                Counter(
                    row["role"] for row in optimized_development.values()
                )
            ),
        },
    )

    search_protocol = search_payload["protocol"]
    metadata_isolation_valid = (
        search_protocol.get("candidate_selection_data")
        == "modeling patients only"
        and search_protocol.get("calibration_used_for_candidate_selection")
        is False
        and search_protocol.get("test_loaded_during_search") is False
        and search_payload["data"].get("modeling_patients") == 225
        and search_payload["data"].get("modeling_positives") == 34
        and search_payload["data"].get(
            "calibration_patients_excluded_from_search"
        )
        == 56
    )
    audit.check(
        "search_isolation_metadata",
        metadata_isolation_valid,
        {
            "protocol": search_protocol,
            "data": search_payload["data"],
        },
    )

    mean_candidates = search_payload["mean_pool_logistic"]["top_candidates"]
    mil_stage_one = search_payload["gated_attention_mil"][
        "stage_one_candidates"
    ]
    mil_stage_two = search_payload["gated_attention_mil"][
        "stage_two_candidates"
    ]
    candidate_payload_valid = (
        len(mean_candidates) == 20
        and all(
            candidate_score_is_modeling_only(item, fold_count=5)
            for item in mean_candidates
        )
        and len(mil_stage_one) > 0
        and all(
            candidate_score_is_modeling_only(item, fold_count=3)
            for item in mil_stage_one
        )
        and len(mil_stage_two) > 0
        and all(
            candidate_score_is_modeling_only(item, fold_count=5)
            for item in mil_stage_two
        )
    )
    audit.check(
        "search_candidate_scores_are_modeling_cv_only",
        candidate_payload_valid,
        {
            "mean_candidates_recorded": len(mean_candidates),
            "mil_stage_one_candidates": len(mil_stage_one),
            "mil_stage_two_candidates": len(mil_stage_two),
            "fold_validation_total": 225,
            "fold_positive_total": 34,
        },
    )

    selected_search = {
        model_name: search_payload[model_name]["selected_config"]
        for model_name in MODEL_NAMES
    }
    selected_consistent = (
        selected_search["mean_pool_logistic"]
        == mean_candidates[0]["config"]
        and selected_search["gated_attention_mil"]
        == mil_stage_two[0]["config"]
        and selected_search
        == optimized_experiment["selected_hyperparameters"]
    )
    audit.check(
        "selected_hyperparameters_match_ranked_search",
        selected_consistent,
        selected_search,
    )

    selected_candidate_scores = {
        "mean_pool_logistic": mean_candidates[0]["score"],
        "gated_attention_mil": mil_stage_two[0]["score"],
    }
    search_score_naming_audit: dict[str, Any] = {}
    for model_name in MODEL_NAMES:
        result_payload = optimized_results[model_name]
        candidate_score = result_payload.get(
            "modeling_oof_search_score",
            selected_candidate_scores[model_name],
        )
        if "modeling_oof_refit_score" in result_payload:
            final_refit_score = result_payload["modeling_oof_refit_score"]
            refit_score_source = "modeling_oof_refit_score"
        else:
            final_refit_score = result_payload[
                "modeling_oof_selection_score"
            ]
            refit_score_source = "legacy modeling_oof_selection_score"
        search_score_source = (
            "modeling_oof_search_score"
            if "modeling_oof_search_score" in result_payload
            else "hyperparameter_search selected candidate"
        )
        score_deltas = {
            key: float(final_refit_score[key] - candidate_score[key])
            for key in ("auprc", "auroc", "worst_fold_auprc")
        }
        search_score_naming_audit[model_name] = {
            "candidate_search_score_source": search_score_source,
            "final_refit_oof_score_source": refit_score_source,
            "search_score_matches_hyperparameter_artifact": all(
                abs(
                    float(candidate_score[key])
                    - float(selected_candidate_scores[model_name][key])
                )
                <= FLOAT_TOLERANCE
                for key in (
                    "auprc",
                    "auroc",
                    "worst_fold_auprc",
                    "mean_fold_auprc",
                )
            ),
            "candidate_search_score": {
                key: candidate_score[key]
                for key in (
                    "auprc",
                    "auroc",
                    "worst_fold_auprc",
                    "mean_fold_auprc",
                )
            },
            "final_refit_oof_score": {
                key: final_refit_score[key]
                for key in (
                    "auprc",
                    "auroc",
                    "worst_fold_auprc",
                    "mean_fold_auprc",
                )
            },
            "final_minus_candidate": score_deltas,
            "same_values": all(
                abs(value) <= FLOAT_TOLERANCE
                for value in score_deltas.values()
            ),
            "audit_note": (
                "Candidate-search score and final-refit OOF score are "
                "different estimands/runs and must not share an ambiguous "
                "single label. The MIL values differ because final OOF "
                "refitting/evaluation uses a different deterministic seed "
                "from stage-two candidate search."
            ),
        }

    source_evidence = inspect_search_source(OPTIMIZER_SOURCE)
    audit.check(
        "search_isolation_source_control_flow",
        source_evidence["valid"],
        source_evidence,
    )

    input_hashes = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
        for path in required
    }
    sample_summary: dict[str, Any] = {
        "development_split_sha256": development_hash,
        "development_patients": len(optimized_development),
        "runs": {},
    }
    prediction_sets: dict[
        str, dict[str, dict[str, dict[str, Any]]]
    ] = {"legacy": {}, "optimized": {}}

    for run_name, run_dir, development in (
        ("legacy", legacy_dir, legacy_development),
        ("optimized", optimized_dir, optimized_development),
    ):
        sample_summary["runs"][run_name] = {}
        for model_name in MODEL_NAMES:
            predictions = parse_predictions(
                run_dir / model_name / "patient_predictions.csv"
            )
            folds = parse_fold_manifest(
                run_dir / model_name / "modeling_outer_folds.csv"
            )
            prediction_sets[run_name][model_name] = predictions
            sample_summary["runs"][run_name][model_name] = (
                validate_prediction_semantics(
                    audit,
                    run_name=run_name,
                    model_name=model_name,
                    predictions=predictions,
                    development=development,
                    fold_manifest=folds,
                )
            )

    for run_name in ("legacy", "optimized"):
        baseline = prediction_sets[run_name]["mean_pool_logistic"]
        mil = prediction_sets[run_name]["gated_attention_mil"]
        same_patients = set(baseline) == set(mil)
        same_metadata = same_patients and all(
            baseline[patient_id]["label"] == mil[patient_id]["label"]
            and baseline[patient_id]["split"] == mil[patient_id]["split"]
            and baseline[patient_id]["outer_fold"]
            == mil[patient_id]["outer_fold"]
            for patient_id in baseline
        )
        audit.check(
            f"{run_name}/models_share_patient_metadata_and_folds",
            same_metadata,
            {"patients": len(set(baseline) & set(mil))},
        )

    cross_run_alignment = True
    for model_name in MODEL_NAMES:
        old = prediction_sets["legacy"][model_name]
        new = prediction_sets["optimized"][model_name]
        if set(old) != set(new) or any(
            old[patient_id]["label"] != new[patient_id]["label"]
            or old[patient_id]["split"] != new[patient_id]["split"]
            or old[patient_id]["outer_fold"] != new[patient_id]["outer_fold"]
            for patient_id in old
        ):
            cross_run_alignment = False
    audit.check(
        "legacy_optimized_patient_id_label_split_fold_alignment",
        cross_run_alignment,
        "all 423 patients align by ID for both models",
    )

    model_payload: dict[str, Any] = {}
    for model_index, model_name in enumerate(MODEL_NAMES):
        legacy_predictions = prediction_sets["legacy"][model_name]
        optimized_predictions = prediction_sets["optimized"][model_name]
        aligned = aligned_test_arrays(
            legacy_predictions, optimized_predictions
        )
        aligned_calibration = aligned_calibration_arrays(
            legacy_predictions, optimized_predictions
        )
        labels = aligned["labels"]
        legacy_probability = aligned["legacy_probability"]
        optimized_probability = aligned["optimized_probability"]
        legacy_threshold = aligned["legacy_threshold"]
        optimized_threshold = aligned["optimized_threshold"]
        recomputed_legacy = binary_metrics(
            labels, legacy_probability, legacy_threshold
        )
        recomputed_optimized = binary_metrics(
            labels, optimized_probability, optimized_threshold
        )

        old_result_json = read_json(
            legacy_dir / model_name / "results.json"
        )
        new_result_json = read_json(
            optimized_dir / model_name / "results.json"
        )
        old_matches, old_differences = compare_metric_payloads(
            recomputed_legacy,
            old_result_json["predefined_test_metrics"],
        )
        new_matches, new_differences = compare_metric_payloads(
            recomputed_optimized,
            new_result_json["predefined_test_metrics"],
        )
        experiment_old_matches, experiment_old_differences = (
            compare_metric_payloads(
                recomputed_legacy,
                legacy_results[model_name]["predefined_test_metrics"],
            )
        )
        experiment_new_matches, experiment_new_differences = (
            compare_metric_payloads(
                recomputed_optimized,
                optimized_results[model_name]["predefined_test_metrics"],
            )
        )
        audit.check(
            f"{model_name}/legacy_test_metrics_recomputed",
            old_matches and experiment_old_matches,
            {
                "model_results_differences": old_differences,
                "experiment_results_differences": (
                    experiment_old_differences
                ),
                "confusion": {
                    key: recomputed_legacy[key]
                    for key in ("tp", "fp", "tn", "fn")
                },
            },
        )
        audit.check(
            f"{model_name}/optimized_test_metrics_recomputed",
            new_matches and experiment_new_matches,
            {
                "model_results_differences": new_differences,
                "experiment_results_differences": (
                    experiment_new_differences
                ),
                "confusion": {
                    key: recomputed_optimized[key]
                    for key in ("tp", "fp", "tn", "fn")
                },
            },
        )

        legacy_target = float(
            legacy_results[model_name]["target_calibration_sensitivity"]
        )
        optimized_target = float(
            optimized_results[model_name][
                "target_calibration_sensitivity"
            ]
        )
        threshold_consistency = (
            close_enough(
                legacy_threshold,
                float(
                    legacy_results[model_name][
                        "threshold_from_calibration_holdout"
                    ]
                ),
            )
            and close_enough(
                optimized_threshold,
                float(
                    optimized_results[model_name][
                        "threshold_from_calibration_holdout"
                    ]
                ),
            )
            and legacy_target != optimized_target
        )
        audit.check(
            f"{model_name}/frozen_thresholds_and_policy_change",
            threshold_consistency,
            {
                "legacy_threshold": legacy_threshold,
                "optimized_threshold": optimized_threshold,
                "legacy_target_sensitivity": legacy_target,
                "optimized_target_sensitivity": optimized_target,
                "threshold_strategy_confounding": True,
            },
        )

        bootstrap = paired_stratified_bootstrap(
            labels,
            legacy_probability,
            optimized_probability,
            legacy_threshold,
            optimized_threshold,
            repetitions=repetitions,
            seed=seed + 1009 * model_index,
        )
        mcnemar = exact_mcnemar(
            labels,
            legacy_probability,
            optimized_probability,
            legacy_threshold,
            optimized_threshold,
        )
        policy_matched: dict[str, Any] = {}
        for policy_index, target in enumerate((0.875, 0.95)):
            legacy_policy_threshold = threshold_at_sensitivity(
                aligned_calibration["labels"],
                aligned_calibration["legacy_probability"],
                target,
            )
            optimized_policy_threshold = threshold_at_sensitivity(
                aligned_calibration["labels"],
                aligned_calibration["optimized_probability"],
                target,
            )
            legacy_policy_metrics = binary_metrics(
                labels,
                legacy_probability,
                legacy_policy_threshold,
            )
            optimized_policy_metrics = binary_metrics(
                labels,
                optimized_probability,
                optimized_policy_threshold,
            )
            policy_seed = (
                seed + 1009 * model_index + 100_003 * (policy_index + 1)
            )
            policy_bootstrap = paired_stratified_bootstrap(
                labels,
                legacy_probability,
                optimized_probability,
                legacy_policy_threshold,
                optimized_policy_threshold,
                repetitions=repetitions,
                seed=policy_seed,
            )
            policy_mcnemar = exact_mcnemar(
                labels,
                legacy_probability,
                optimized_probability,
                legacy_policy_threshold,
                optimized_policy_threshold,
            )
            policy_matched[
                f"target_{str(target).replace('.', '_')}"
            ] = {
                "target_sensitivity": target,
                "thresholds": {
                    "legacy": legacy_policy_threshold,
                    "optimized": optimized_policy_threshold,
                    "source": (
                        "independently recomputed from each run's "
                        "calibration_holdout probabilities"
                    ),
                },
                "test_metrics": {
                    "legacy": legacy_policy_metrics,
                    "optimized": optimized_policy_metrics,
                },
                "paired_bootstrap_delta_optimized_minus_legacy": (
                    policy_bootstrap
                ),
                "mcnemar_accuracy": policy_mcnemar,
                "bootstrap_seed": policy_seed,
            }

        legacy_0875_expected = {
            "mean_pool_logistic": {
                "threshold": 0.180339,
                "accuracy": 0.788732,
                "balanced_accuracy": 0.718615,
                "sensitivity": 0.619048,
                "specificity": 0.818182,
                "f1": 0.464286,
            },
            "gated_attention_mil": {
                "threshold": 0.135743,
                "accuracy": 0.640845,
                "balanced_accuracy": 0.690870,
                "sensitivity": 0.761905,
                "specificity": 0.619835,
                "f1": 0.385542,
            },
        }[model_name]
        legacy_0875_observed = policy_matched["target_0_875"]
        hand_check = (
            abs(
                legacy_0875_observed["thresholds"]["legacy"]
                - legacy_0875_expected["threshold"]
            )
            < 1e-6
            and all(
                abs(
                    float(
                        legacy_0875_observed["test_metrics"]["legacy"][key]
                    )
                    - legacy_0875_expected[key]
                )
                < 1e-6
                for key in (
                    "accuracy",
                    "balanced_accuracy",
                    "sensitivity",
                    "specificity",
                    "f1",
                )
            )
        )
        audit.check(
            f"{model_name}/legacy_0_875_policy_recalculation",
            hand_check,
            {
                "threshold": legacy_0875_observed["thresholds"]["legacy"],
                "metrics": {
                    key: legacy_0875_observed["test_metrics"]["legacy"][key]
                    for key in (
                        "accuracy",
                        "balanced_accuracy",
                        "sensitivity",
                        "specificity",
                        "f1",
                    )
                },
            },
        )
        secondary = optimized_results[model_name][
            "secondary_high_sensitivity_operating_point"
        ]
        policy_thresholds_match_reported = (
            close_enough(
                policy_matched["target_0_95"]["thresholds"]["legacy"],
                legacy_threshold,
            )
            and close_enough(
                policy_matched["target_0_875"]["thresholds"]["optimized"],
                optimized_threshold,
            )
            and close_enough(
                policy_matched["target_0_95"]["thresholds"]["optimized"],
                float(secondary["threshold"]),
            )
        )
        audit.check(
            f"{model_name}/policy_matched_thresholds_recomputed",
            policy_thresholds_match_reported,
            {
                "legacy_0_95": (
                    policy_matched["target_0_95"]["thresholds"]["legacy"]
                ),
                "optimized_0_875": (
                    policy_matched["target_0_875"]["thresholds"]["optimized"]
                ),
                "optimized_0_95": (
                    policy_matched["target_0_95"]["thresholds"]["optimized"]
                ),
            },
        )
        recomputed_delta = {
            key: float(recomputed_optimized[key] - recomputed_legacy[key])
            for key in PAIRED_KEYS
        }
        comparison_model = existing_comparison["models"][model_name]
        comparison_valid = True
        comparison_differences: dict[str, Any] = {}
        for run_key, recomputed in (
            ("legacy", recomputed_legacy),
            ("optimized", recomputed_optimized),
        ):
            for key in (*COUNT_KEYS, *METRIC_KEYS, "threshold"):
                observed = comparison_model[run_key][key]
                expected = recomputed[key]
                if key in COUNT_KEYS:
                    matches = int(observed) == int(expected)
                else:
                    matches = close_enough(
                        float(observed), float(expected)
                    )
                if not matches:
                    comparison_valid = False
                    comparison_differences[
                        f"{run_key}.{key}"
                    ] = {
                        "comparison": observed,
                        "recomputed": expected,
                    }
        for key in PAIRED_KEYS:
            observed = float(comparison_model["delta"][key])
            expected = recomputed_delta[key]
            if not close_enough(observed, expected):
                comparison_valid = False
                comparison_differences[f"delta.{key}"] = {
                    "comparison": observed,
                    "recomputed": expected,
                }
        audit.check(
            f"{model_name}/existing_optimization_comparison_points",
            comparison_valid,
            comparison_differences,
        )
        model_payload[model_name] = {
            "test_patients": len(labels),
            "test_positives": int(labels.sum()),
            "patient_id_alignment": True,
            "thresholds": {
                "legacy": legacy_threshold,
                "optimized": optimized_threshold,
                "legacy_target_sensitivity": legacy_target,
                "optimized_target_sensitivity": optimized_target,
                "both_frozen_from_each_runs_calibration_holdout": True,
                "threshold_strategy_confounding": True,
                "warning": (
                    "Threshold-dependent deltas combine model changes and "
                    "a target-sensitivity policy change (legacy 0.95 versus "
                    "optimized 0.875)."
                ),
            },
            "test_metrics": {
                "legacy": recomputed_legacy,
                "optimized": recomputed_optimized,
            },
            "paired_bootstrap_delta_optimized_minus_legacy": bootstrap,
            "mcnemar_accuracy": mcnemar,
            "direct_comparison_bootstrap_seed": (
                seed + 1009 * model_index
            ),
            "policy_matched_comparisons": policy_matched,
        }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "status": "PASS" if not audit.failures else "FAIL",
        "validator": {
            "path": str(Path(__file__).resolve().relative_to(ROOT)).replace(
                "\\", "/"
            ),
            "sha256": sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "optimized_dir": str(optimized_dir),
            "legacy_dir": str(legacy_dir),
            "sha256": input_hashes,
        },
        "methodology": {
            "pairing": "patient_id",
            "bootstrap": (
                "patient-level stratified paired percentile bootstrap; "
                "identical resampled patient indices for legacy and optimized"
            ),
            "bootstrap_repetitions": repetitions,
            "bootstrap_seed": seed,
            "confidence_level": 0.95,
            "delta_direction": "optimized minus legacy",
            "mcnemar": (
                "exact two-sided conditional binomial test on discordant "
                "patient-level correctness"
            ),
            "p_sign_note": (
                "bootstrap two-sided sign probabilities are descriptive, "
                "not permutation-test p-values"
            ),
        },
        "search_isolation": {
            "metadata_evidence": {
                "protocol": search_protocol,
                "data": search_payload["data"],
            },
            "candidate_payload_evidence": {
                "mean_recorded_candidates": len(mean_candidates),
                "mil_stage_one_candidates": len(mil_stage_one),
                "mil_stage_two_candidates": len(mil_stage_two),
                "all_scores_use_modeling_fold_totals": (
                    candidate_payload_valid
                ),
            },
            "score_naming_audit": search_score_naming_audit,
            "source_control_flow_evidence": source_evidence,
            "conclusion": (
                "Candidate search used modeling-patient CV only; calibration "
                "was excluded from candidate scoring and TEST was loaded only "
                "after search results were frozen."
            ),
        },
        "sample_integrity": sample_summary,
        "models": model_payload,
        "threshold_strategy_warning": (
            "Each run is evaluated at its own calibration-frozen threshold. "
            "Legacy used target sensitivity 0.95, whereas the optimized "
            "primary operating point used 0.875. Consequently, Accuracy, "
            "Sensitivity, Specificity, Balanced accuracy and F1 deltas are "
            "confounded by both model and threshold-policy changes."
        ),
        "policy_matched_note": (
            "Policy-matched comparisons independently derive both legacy "
            "and optimized thresholds from their own calibration-holdout "
            "probabilities at the same target sensitivity (0.875 or 0.95), "
            "then apply those frozen thresholds to the paired TEST patients."
        ),
        "post_hoc_warning": (
            "The legacy TEST results had already been viewed before "
            "optimization. Optimized TEST comparisons are exploratory and "
            "do not constitute a new blinded external validation."
        ),
        "checks": audit.checks,
        "failure_count": len(audit.failures),
    }
    return payload


def write_outputs(
    optimized_dir: Path,
    payload: dict[str, Any],
) -> tuple[Path, Path]:
    json_path = optimized_dir / "optimization_validation.json"
    markdown_path = optimized_dir / "VALIDATION.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_markdown(payload),
        encoding="utf-8",
    )
    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Independently validate legacy versus optimized TCGA-CRC-DX "
            "patient-level model artifacts."
        )
    )
    parser.add_argument(
        "--optimized",
        type=Path,
        default=DEFAULT_OPTIMIZED,
    )
    parser.add_argument(
        "--legacy",
        type=Path,
        default=DEFAULT_LEGACY,
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10_000,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260726,
    )
    arguments = parser.parse_args()
    optimized_dir = arguments.optimized
    legacy_dir = arguments.legacy
    if not optimized_dir.is_absolute():
        optimized_dir = ROOT / optimized_dir
    if not legacy_dir.is_absolute():
        legacy_dir = ROOT / legacy_dir
    optimized_dir = optimized_dir.resolve()
    legacy_dir = legacy_dir.resolve()
    payload = run_validation(
        optimized_dir,
        legacy_dir,
        repetitions=arguments.bootstrap,
        seed=arguments.seed,
    )
    json_path, markdown_path = write_outputs(optimized_dir, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "checks": len(payload["checks"]),
                "failures": payload["failure_count"],
                "bootstrap_repetitions": arguments.bootstrap,
                "json": str(json_path),
                "markdown": str(markdown_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
