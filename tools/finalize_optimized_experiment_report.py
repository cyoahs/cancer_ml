from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable


MODEL_NAMES = ("mean_pool_logistic", "gated_attention_mil")
MODEL_LABELS = {
    "mean_pool_logistic": "均值池化逻辑回归",
    "gated_attention_mil": "门控注意力 MIL",
}
VERSION_LABELS = {
    "legacy": "旧版",
    "optimized": "调参后",
}
TARGET_POLICIES = {
    "sensitivity_at_least_0_95": 0.95,
    "sensitivity_at_least_0_875": 0.875,
    "sensitivity_at_least_0_75": 0.75,
}
OBJECTIVE_POLICIES = {
    "max_calibration_f1": "f1",
    "max_calibration_balanced_accuracy": "balanced_accuracy",
    "max_calibration_accuracy": "accuracy",
}
DELTA_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "f1",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
    )


def _normalised_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _search_candidates(
    search_payload: dict[str, Any],
    model_name: str,
) -> list[dict[str, Any]]:
    model_payload = search_payload.get(model_name)
    if not isinstance(model_payload, dict):
        raise KeyError(f"Missing search payload for {model_name}")
    key = (
        "top_candidates"
        if model_name == "mean_pool_logistic"
        else "stage_two_candidates"
    )
    candidates = model_payload.get(key)
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"Missing {key} for {model_name}")
    return candidates


def _true_search_score(
    search_payload: dict[str, Any],
    model_name: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    model_payload = search_payload[model_name]
    selected_config = model_payload.get("selected_config")
    if not isinstance(selected_config, dict):
        raise ValueError(f"Missing selected_config for {model_name}")
    result_config = result.get("optimization_config")
    if _normalised_json(selected_config) != _normalised_json(result_config):
        raise ValueError(
            f"Selected config differs from result config for {model_name}"
        )
    selected_key = _normalised_json(selected_config)
    matching = [
        item
        for item in _search_candidates(search_payload, model_name)
        if _normalised_json(item.get("config")) == selected_key
    ]
    if len(matching) != 1:
        raise ValueError(
            f"Expected one selected search candidate for {model_name}; "
            f"found {len(matching)}"
        )
    score = matching[0].get("score")
    if not isinstance(score, dict):
        raise ValueError(f"Selected search score is missing for {model_name}")
    return copy.deepcopy(score)


def _enrich_result_scores(
    result: dict[str, Any],
    search_payload: dict[str, Any],
) -> dict[str, Any]:
    enriched = copy.deepcopy(result)
    model_name = enriched.get("model")
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unexpected model: {model_name!r}")

    if "modeling_oof_refit_score" in enriched:
        refit_score = copy.deepcopy(enriched["modeling_oof_refit_score"])
    elif "modeling_oof_selection_score" in enriched:
        refit_score = copy.deepcopy(enriched["modeling_oof_selection_score"])
    else:
        raise KeyError(f"Missing OOF refit score for {model_name}")

    enriched.pop("modeling_oof_selection_score", None)
    enriched["modeling_oof_search_score"] = _true_search_score(
        search_payload,
        model_name,
        enriched,
    )
    enriched["modeling_oof_refit_score"] = refit_score
    enriched["modeling_oof_score_note"] = (
        "modeling_oof_search_score is the score that selected the frozen "
        "hyperparameters; modeling_oof_refit_score is a later CV rerun with "
        "the finalization seed and is not an independent validation estimate"
    )
    enriched["folds_role"] = (
        "folds records the modeling_oof_refit_score rerun"
    )
    return enriched


def _load_split_predictions(
    path: Path,
) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    split_rows: dict[str, list[dict[str, Any]]] = {
        "calibration_holdout": [],
        "predefined_test": [],
    }
    for row in rows:
        split = row.get("split", "")
        if split not in split_rows:
            continue
        patient_id = row.get("patient_id", "").strip()
        if not patient_id:
            raise ValueError(f"Missing patient_id in {path}")
        label = int(row["label"])
        probability = float(row["probability"])
        if label not in (0, 1):
            raise ValueError(f"Non-binary label in {path}: {label}")
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Invalid probability in {path}: {probability}"
            )
        split_rows[split].append(
            {
                "patient_id": patient_id,
                "label": label,
                "probability": probability,
            }
        )
    for split, values in split_rows.items():
        if not values:
            raise ValueError(f"No {split} predictions in {path}")
        patient_ids = [item["patient_id"] for item in values]
        if len(patient_ids) != len(set(patient_ids)):
            raise ValueError(f"Duplicate {split} patient in {path}")
        labels = {item["label"] for item in values}
        if labels != {0, 1}:
            raise ValueError(f"{split} lacks both classes in {path}")
    return split_rows


def _binary_metrics(
    rows: Iterable[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    values = list(rows)
    tp = fp = tn = fn = 0
    brier_sum = 0.0
    for row in values:
        label = int(row["label"])
        probability = float(row["probability"])
        prediction = int(probability >= threshold)
        brier_sum += (probability - label) ** 2
        if label == 1 and prediction == 1:
            tp += 1
        elif label == 0 and prediction == 1:
            fp += 1
        elif label == 0 and prediction == 0:
            tn += 1
        else:
            fn += 1
    positives = tp + fn
    negatives = tn + fp
    n = len(values)
    sensitivity = tp / positives if positives else 0.0
    specificity = tn / negatives if negatives else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "n": n,
        "positives": positives,
        "negatives": negatives,
        "threshold": float(threshold),
        "brier": brier_sum / n,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "balanced_accuracy": (sensitivity + specificity) / 2.0,
        "accuracy": (tp + tn) / n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "predicted_positives": tp + fp,
        "predicted_negatives": tn + fn,
    }


def _candidate_thresholds(
    rows: Iterable[dict[str, Any]],
) -> list[float]:
    probabilities = [float(row["probability"]) for row in rows]
    return sorted(set([0.0, 1.0, *probabilities]))


def _degeneracy(metrics: dict[str, Any]) -> dict[str, Any]:
    n = int(metrics["n"])
    positive_predictions = int(metrics["predicted_positives"])
    if positive_predictions == 0:
        kind = "all_negative"
        warning = (
            "Degenerate all-negative classifier; raw accuracy is driven by "
            "class prevalence and this point is not clinically useful."
        )
    elif positive_predictions == n:
        kind = "all_positive"
        warning = (
            "Degenerate all-positive classifier; raw accuracy is driven by "
            "class prevalence and this point is not clinically useful."
        )
    else:
        kind = "none"
        warning = None
    return {
        "is_degenerate": kind != "none",
        "kind": kind,
        "warning": warning,
    }


def _operating_point(
    policy_name: str,
    policy_description: str,
    threshold: float,
    calibration_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    tie_count: int,
    tie_break_policy: str,
) -> dict[str, Any]:
    calibration_metrics = _binary_metrics(calibration_rows, threshold)
    test_metrics = _binary_metrics(test_rows, threshold)
    return {
        "policy": policy_name,
        "selection_data": "calibration_holdout only",
        "evaluation_data": "predefined_test; descriptive post-hoc",
        "selection_rule": policy_description,
        "tie_break_policy": tie_break_policy,
        "tie_count": tie_count,
        "threshold": threshold,
        "calibration_metrics": calibration_metrics,
        "predefined_test_metrics": test_metrics,
        "calibration_degeneracy": _degeneracy(calibration_metrics),
        "predefined_test_degeneracy": _degeneracy(test_metrics),
    }


def _select_sensitivity_target(
    calibration_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    target: float,
) -> dict[str, Any]:
    feasible: list[tuple[float, float, dict[str, Any]]] = []
    for threshold in _candidate_thresholds(calibration_rows):
        metrics = _binary_metrics(calibration_rows, threshold)
        if metrics["sensitivity"] + 1e-12 >= target:
            feasible.append(
                (metrics["specificity"], threshold, metrics)
            )
    if not feasible:
        threshold = 0.0
        tie_count = 0
    else:
        best_specificity = max(item[0] for item in feasible)
        tied = [
            item
            for item in feasible
            if math.isclose(
                item[0],
                best_specificity,
                rel_tol=0.0,
                abs_tol=1e-15,
            )
        ]
        threshold = max(item[1] for item in tied)
        tie_count = len(tied)
    target_text = format(target, ".3f").rstrip("0").rstrip(".")
    return _operating_point(
        f"sensitivity_at_least_{target_text.replace('.', '_')}",
        (
            "maximum calibration specificity with empirical calibration "
            f"sensitivity >= {target_text}"
        ),
        threshold,
        calibration_rows,
        test_rows,
        tie_count=tie_count,
        tie_break_policy=(
            "highest threshold among equal-specificity feasible points"
        ),
    )


def _select_objective(
    calibration_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    policy_name: str,
    metric_name: str,
) -> dict[str, Any]:
    evaluated: list[tuple[float, float, float, float]] = []
    for threshold in _candidate_thresholds(calibration_rows):
        metrics = _binary_metrics(calibration_rows, threshold)
        evaluated.append(
            (
                float(metrics[metric_name]),
                float(metrics["sensitivity"]),
                float(metrics["specificity"]),
                threshold,
            )
        )
    best_value = max(item[0] for item in evaluated)
    tied = [
        item
        for item in evaluated
        if math.isclose(
            item[0],
            best_value,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
    ]
    chosen = max(tied, key=lambda item: (item[1], item[2], item[3]))
    point = _operating_point(
        policy_name,
        f"maximum calibration {metric_name}",
        chosen[3],
        calibration_rows,
        test_rows,
        tie_count=len(tied),
        tie_break_policy=(
            "higher calibration sensitivity, then specificity, then "
            "threshold"
        ),
    )
    if metric_name == "accuracy":
        point["raw_accuracy_warning"] = (
            "Raw accuracy is prevalence-sensitive. A maximizer can be an "
            "all-negative classifier when negatives dominate."
        )
    return point


def _analyse_model_predictions(
    predictions: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    calibration_rows = predictions["calibration_holdout"]
    test_rows = predictions["predefined_test"]
    points: dict[str, Any] = {}
    for policy_name, target in TARGET_POLICIES.items():
        point = _select_sensitivity_target(
            calibration_rows,
            test_rows,
            target,
        )
        points[policy_name] = point
    for policy_name, metric_name in OBJECTIVE_POLICIES.items():
        points[policy_name] = _select_objective(
            calibration_rows,
            test_rows,
            policy_name,
            metric_name,
        )
    return {
        "calibration_summary": {
            "n": len(calibration_rows),
            "positives": sum(row["label"] for row in calibration_rows),
            "negatives": sum(
                1 - row["label"] for row in calibration_rows
            ),
        },
        "predefined_test_summary": {
            "n": len(test_rows),
            "positives": sum(row["label"] for row in test_rows),
            "negatives": sum(1 - row["label"] for row in test_rows),
        },
        "operating_points": points,
    }


def _validate_patient_alignment(
    prediction_sets: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    reference: dict[str, dict[str, int]] | None = None
    for version in ("legacy", "optimized"):
        for model_name in MODEL_NAMES:
            current: dict[str, int] = {}
            for split, rows in prediction_sets[version][model_name].items():
                for row in rows:
                    key = f"{split}:{row['patient_id']}"
                    current[key] = int(row["label"])
            if reference is None:
                reference = current
            elif current != reference:
                raise ValueError(
                    "Patient labels/splits differ across versions or models: "
                    f"{version}/{model_name}"
                )


def _same_policy_comparison(
    datasets: dict[str, Any],
) -> dict[str, Any]:
    comparison: dict[str, Any] = {}
    for policy_name in (
        "sensitivity_at_least_0_875",
        "sensitivity_at_least_0_95",
    ):
        policy_payload: dict[str, Any] = {"models": {}}
        for model_name in MODEL_NAMES:
            legacy = datasets["legacy"]["models"][model_name][
                "operating_points"
            ][policy_name]
            optimized = datasets["optimized"]["models"][model_name][
                "operating_points"
            ][policy_name]
            legacy_metrics = legacy["predefined_test_metrics"]
            optimized_metrics = optimized["predefined_test_metrics"]
            policy_payload["models"][model_name] = {
                "legacy": legacy,
                "optimized": optimized,
                "descriptive_optimized_minus_legacy": {
                    metric: (
                        optimized_metrics[metric] - legacy_metrics[metric]
                    )
                    for metric in DELTA_METRICS
                },
                "warning": (
                    "Descriptive paired-dataset change only; it combines "
                    "model fitting and calibration changes and is not a "
                    "causal estimate of hyperparameter optimization."
                ),
            }
        comparison[policy_name] = policy_payload
    return comparison


def _build_operating_point_analysis(
    output: Path,
    legacy: Path,
) -> dict[str, Any]:
    prediction_sets: dict[
        str,
        dict[str, dict[str, list[dict[str, Any]]]],
    ] = {"legacy": {}, "optimized": {}}
    for version, root in (("legacy", legacy), ("optimized", output)):
        for model_name in MODEL_NAMES:
            prediction_sets[version][model_name] = (
                _load_split_predictions(
                    root / model_name / "patient_predictions.csv"
                )
            )
    _validate_patient_alignment(prediction_sets)

    datasets: dict[str, Any] = {}
    for version, root in (("legacy", legacy), ("optimized", output)):
        datasets[version] = {
            "label": VERSION_LABELS[version],
            "source_directory": str(root),
            "models": {
                model_name: _analyse_model_predictions(
                    prediction_sets[version][model_name]
                )
                for model_name in MODEL_NAMES
            },
        }
    return {
        "schema_version": 1,
        "analysis_scope": (
            "Operating-point policies enumerated from each model/version's "
            "own calibration_holdout probabilities and applied unchanged to "
            "that model/version's predefined_test probabilities."
        ),
        "selection_guardrail": (
            "No predefined_test label or metric is used to calculate any "
            "threshold."
        ),
        "policy_level_post_hoc_warning": (
            "The legacy TEST had already been viewed before this policy "
            "enumeration. Choosing a policy now because it looks best on "
            "TEST would be policy-level leakage; all TEST results here are "
            "exploratory and require a new blind or external validation set."
        ),
        "probability_precision_note": (
            "Thresholds are selected from probabilities serialized in each "
            "patient_predictions.csv. Ties use the deterministic policies "
            "stored with each operating point."
        ),
        "datasets": datasets,
        "same_policy_comparison": _same_policy_comparison(datasets),
    }


def _fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _confusion(metrics: dict[str, Any]) -> str:
    return (
        f"{metrics['tp']}/{metrics['fp']}/"
        f"{metrics['tn']}/{metrics['fn']}"
    )


def _point_table(
    analysis: dict[str, Any],
    versions: Iterable[str],
    policy_name: str,
) -> list[str]:
    lines = [
        "| 版本 | 模型 | 阈值 | Accuracy | Balanced accuracy | "
        "Sensitivity | Specificity | F1 | TP/FP/TN/FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for version in versions:
        for model_name in MODEL_NAMES:
            point = analysis["datasets"][version]["models"][model_name][
                "operating_points"
            ][policy_name]
            metrics = point["predefined_test_metrics"]
            lines.append(
                f"| {VERSION_LABELS[version]} | "
                f"{MODEL_LABELS[model_name]} | "
                f"{_fmt(point['threshold'], 6)} | "
                f"{_fmt(metrics['accuracy'])} | "
                f"{_fmt(metrics['balanced_accuracy'])} | "
                f"{_fmt(metrics['sensitivity'])} | "
                f"{_fmt(metrics['specificity'])} | "
                f"{_fmt(metrics['f1'])} | "
                f"{_confusion(metrics)} |"
            )
    return lines


def _score_table(
    optimized_results: dict[str, dict[str, Any]],
    legacy_results: dict[str, dict[str, Any]],
) -> list[str]:
    lines = [
        "| 版本 | 模型 | OOF 分数角色 | AUPRC | AUROC | 最差折 AUPRC |",
        "|---|---|---|---:|---:|---:|",
    ]
    for model_name in MODEL_NAMES:
        legacy_oof = legacy_results[model_name][
            "modeling_oof_metrics_at_0_5"
        ]
        lines.append(
            f"| 旧版 | {MODEL_LABELS[model_name]} | 旧实验 OOF 描述 | "
            f"{_fmt(legacy_oof['auprc'])} | "
            f"{_fmt(legacy_oof['auroc'])} | — |"
        )
        result = optimized_results[model_name]
        search_score = result["modeling_oof_search_score"]
        refit_score = result["modeling_oof_refit_score"]
        lines.append(
            f"| 调参后 | {MODEL_LABELS[model_name]} | "
            f"候选选择分数 | {_fmt(search_score['auprc'])} | "
            f"{_fmt(search_score['auroc'])} | "
            f"{_fmt(search_score['worst_fold_auprc'])} |"
        )
        lines.append(
            f"| 调参后 | {MODEL_LABELS[model_name]} | "
            f"最终化随机种子复跑 | {_fmt(refit_score['auprc'])} | "
            f"{_fmt(refit_score['auroc'])} | "
            f"{_fmt(refit_score['worst_fold_auprc'])} |"
        )
    return lines


def _test_discrimination_table(
    optimized_results: dict[str, dict[str, Any]],
    legacy_results: dict[str, dict[str, Any]],
) -> list[str]:
    lines = [
        "| 版本 | 模型 | AUROC | AUPRC | Brier |",
        "|---|---|---:|---:|---:|",
    ]
    for version, results in (
        ("legacy", legacy_results),
        ("optimized", optimized_results),
    ):
        for model_name in MODEL_NAMES:
            metrics = results[model_name]["predefined_test_metrics"]
            lines.append(
                f"| {VERSION_LABELS[version]} | "
                f"{MODEL_LABELS[model_name]} | "
                f"{_fmt(metrics['auroc'])} | "
                f"{_fmt(metrics['auprc'])} | "
                f"{_fmt(metrics['brier'])} |"
            )
    return lines


def _objective_table(
    analysis: dict[str, Any],
    version: str,
) -> list[str]:
    lines = [
        "| 模型 | 校准目标 | 阈值 | TEST Accuracy | TEST BA | "
        "TEST Sensitivity | TEST Specificity | TEST F1 | 退化 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    labels = {
        "max_calibration_f1": "F1 最大",
        "max_calibration_balanced_accuracy": "BA 最大",
        "max_calibration_accuracy": "raw accuracy 最大",
    }
    for model_name in MODEL_NAMES:
        points = analysis["datasets"][version]["models"][model_name][
            "operating_points"
        ]
        for policy_name in OBJECTIVE_POLICIES:
            point = points[policy_name]
            metrics = point["predefined_test_metrics"]
            degeneracy = point["calibration_degeneracy"]
            degenerate_text = (
                degeneracy["kind"]
                if degeneracy["is_degenerate"]
                else "否"
            )
            tie_text = (
                f"；{point['tie_count']} 个并列"
                if point["tie_count"] > 1
                else ""
            )
            lines.append(
                f"| {MODEL_LABELS[model_name]} | "
                f"{labels[policy_name]}{tie_text} | "
                f"{_fmt(point['threshold'], 6)} | "
                f"{_fmt(metrics['accuracy'])} | "
                f"{_fmt(metrics['balanced_accuracy'])} | "
                f"{_fmt(metrics['sensitivity'])} | "
                f"{_fmt(metrics['specificity'])} | "
                f"{_fmt(metrics['f1'])} | {degenerate_text} |"
            )
    return lines


def _paired_comparison_lines(path: Path) -> list[str]:
    if not path.is_file():
        return [
            "优化版模型间 paired comparison 文件缺失，未展示模型差异区间。"
        ]
    paired = _read_json(path)
    lines = [
        "差值方向为“门控注意力 MIL − 均值池化逻辑回归”：",
        "",
        "| 指标 | 差值 | 95% CI | 双侧 p |",
        "|---|---:|---:|---:|",
    ]
    for metric in ("auroc", "auprc"):
        value = paired[metric]
        lines.append(
            f"| {metric.upper()} | {_fmt(value['value'])} | "
            f"[{_fmt(value['lower'])}, {_fmt(value['upper'])}] | "
            f"{_fmt(value['p_two_sided'])} |"
        )
    lines.extend(
        [
            "",
            "两项区间均跨 0；本实验没有证明任一优化版模型的排序性能"
            "优于另一模型。",
        ]
    )
    return lines


def _render_report(
    output: Path,
    legacy: Path,
    experiment: dict[str, Any],
    analysis: dict[str, Any],
) -> str:
    optimized_results = {
        result["model"]: result for result in experiment["results"]
    }
    legacy_results = {
        model_name: _read_json(legacy / model_name / "results.json")
        for model_name in MODEL_NAMES
    }
    main_policy = "sensitivity_at_least_0_875"
    high_policy = "sensitivity_at_least_0_95"
    accuracy_policy = "sensitivity_at_least_0_75"

    optimized_baseline_main = analysis["datasets"]["optimized"]["models"][
        "mean_pool_logistic"
    ]["operating_points"][main_policy]
    optimized_mil_main = analysis["datasets"]["optimized"]["models"][
        "gated_attention_mil"
    ]["operating_points"][main_policy]
    optimized_baseline_high = analysis["datasets"]["optimized"]["models"][
        "mean_pool_logistic"
    ]["operating_points"][high_policy]
    optimized_mil_high = analysis["datasets"]["optimized"]["models"][
        "gated_attention_mil"
    ]["operating_points"][high_policy]
    optimized_mil_accuracy = analysis["datasets"]["optimized"]["models"][
        "gated_attention_mil"
    ]["operating_points"][accuracy_policy]

    baseline_main_metrics = optimized_baseline_main[
        "predefined_test_metrics"
    ]
    mil_main_metrics = optimized_mil_main["predefined_test_metrics"]
    baseline_high_metrics = optimized_baseline_high[
        "predefined_test_metrics"
    ]
    mil_high_metrics = optimized_mil_high["predefined_test_metrics"]
    mil_accuracy_metrics = optimized_mil_accuracy[
        "predefined_test_metrics"
    ]

    lines = [
        "# TCGA-CRC-DX 患者级 MSI 预测：调参后最终审慎报告",
        "",
        "> **重要：这是 post-hoc 探索性分析。** 旧版 TEST 已被查看。"
        "候选超参数没有使用 TEST 选择，但现在若根据下列 TEST 表现选择"
        "模型或阈值策略，仍会形成模型级或策略级泄漏。所有 TEST 数值只作"
        "描述，正式定版需要新的盲测或外部验证队列。",
        "",
        "## 数据与分析边界",
        "",
        f"- modeling：{experiment['data']['modeling']['patients']} 名患者，"
        f"{experiment['data']['modeling']['positives']} 名 MSI-H；仅用于"
        "候选超参数交叉验证。",
        f"- calibration："
        f"{experiment['data']['calibration_holdout']['patients']} 名患者，"
        f"{experiment['data']['calibration_holdout']['positives']} 名 "
        "MSI-H；仅用于 Platt 校准和阈值计算。",
        f"- predefined TEST：{experiment['data']['test']['patients']} 名"
        f"患者，{experiment['data']['test']['positives']} 名 MSI-H；"
        "本轮仅作探索性描述。",
        "- 每个工作点都由对应版本、对应模型自己的 calibration 概率"
        "确定，再原样应用于其 TEST 概率；没有使用 TEST 标签计算阈值。",
        "",
        "## 超参数搜索分数与最终化复跑分数",
        "",
        "候选选择分数才是冻结超参数的依据。最终化复跑使用另一随机种子，"
        "用于观察复现稳定性，不是独立验证，也不应再称为 selection score。",
        "",
        *_score_table(optimized_results, legacy_results),
        "",
        "均值池化旧版 OOF AUPRC 略高于调参后候选选择分数；因此不能宣称"
        "该模型的开发集主指标已得到改善。MIL 的复跑分数与搜索分数也有"
        "可见差异，提示随机训练及采样不确定性。",
        "",
        "## 优化版主工作点：calibration 经验灵敏度 ≥ 0.875",
        "",
        *_point_table(analysis, ("optimized",), main_policy),
        "",
        "若必须给出一个探索性默认“平衡工作点”，均值池化逻辑回归更合适："
        f"其 TEST balanced accuracy 为 "
        f"{_fmt(baseline_main_metrics['balanced_accuracy'])}，敏感度为 "
        f"{_fmt(baseline_main_metrics['sensitivity'])}；MIL 分别为 "
        f"{_fmt(mil_main_metrics['balanced_accuracy'])} 和 "
        f"{_fmt(mil_main_metrics['sensitivity'])}。MIL 较高的 raw "
        "accuracy 主要伴随更高特异度和更低敏感度，不能据此称为更平衡。",
        "",
        "## 优化版次要高敏工作点：calibration 目标灵敏度 ≥ 0.95",
        "",
        "“0.95”是 calibration 目标，不是 TEST 已达到 95% 灵敏度。",
        "",
        *_point_table(analysis, ("optimized",), high_policy),
        "",
        "在仅比较优化版、且采用同一 calibration 目标的前提下，可暂定 "
        "MIL 为高敏工作点：两模型 TEST 敏感度相同，MIL 的 FP 为 "
        f"{mil_high_metrics['fp']}，均值池化为 "
        f"{baseline_high_metrics['fp']}。这只是两个阴性样本的边际差异，"
        "不构成模型优越性的证据。",
        "",
        "## 可选较高准确率工作点：calibration 经验灵敏度 ≥ 0.75",
        "",
        *_point_table(analysis, ("optimized",), accuracy_policy),
        "",
        "MIL 的该候选点仅由 calibration 选择，TEST accuracy 为 "
        f"{_fmt(mil_accuracy_metrics['accuracy'])}，balanced accuracy 为 "
        f"{_fmt(mil_accuracy_metrics['balanced_accuracy'])}，但 TEST "
        f"敏感度只有 {_fmt(mil_accuracy_metrics['sensitivity'])}。"
        "它只能称为“较高准确率/中等敏感度探索点”，不能称为高敏点。"
        "由于阈值策略枚举发生在旧 TEST 已被查看之后，不能按当前 TEST "
        "表现选中该点后仍声称无偏。",
        "",
        "## 同策略的新旧版本对照",
        "",
        "下表严格让新旧模型分别在自己的 calibration 上执行同一阈值"
        "规则。即便如此，差异仍同时包含训练、校准和随机性的变化；"
        "它不是超参数优化的因果效应。",
        "",
        "### 同一 calibration 目标：经验灵敏度 ≥ 0.875",
        "",
        *_point_table(
            analysis,
            ("legacy", "optimized"),
            main_policy,
        ),
        "",
        "### 同一 calibration 目标：经验灵敏度 ≥ 0.95",
        "",
        *_point_table(
            analysis,
            ("legacy", "optimized"),
            high_policy,
        ),
        "",
        "严禁把跨策略比较（例如旧版 0.95 与调参后 0.875）的 "
        "Accuracy、Sensitivity、Specificity 或 F1 差异归因于调参。",
        "",
        "## 校准集目标函数最大化的敏感性分析",
        "",
        "所有阈值仍只由 calibration 选择。并列时依次选择较高 calibration "
        "敏感度、较高特异度、较高阈值。raw accuracy 会受 85% 左右的"
        "阴性占比支配，必须检查退化分类器。",
        "",
        "### 调参后模型",
        "",
        *_objective_table(analysis, "optimized"),
        "",
        "### 旧版模型",
        "",
        *_objective_table(analysis, "legacy"),
        "",
        "任何标记为 `all_negative` 或 `all_positive` 的点均为退化解，"
        "不得作为临床工作点推荐。",
        "",
        "## TEST 排序与概率性能",
        "",
        *_test_discrimination_table(
            optimized_results,
            legacy_results,
        ),
        "",
        "这些变化是同一已查看 TEST 上的描述性结果，没有经过全流程重复"
        "训练不确定性校正，也不代表统计学显著改善。",
        "",
        "## 优化版模型间 paired comparison",
        "",
        *_paired_comparison_lines(
            output / "paired_model_comparison.json"
        ),
        "",
        "## 锁定超参数",
        "",
    ]
    for model_name in MODEL_NAMES:
        lines.extend(
            [
                f"### {MODEL_LABELS[model_name]}",
                "",
                "```json",
                json.dumps(
                    optimized_results[model_name]["optimization_config"],
                    ensure_ascii=False,
                    indent=2,
                ),
                "```",
                "",
            ]
        )
    lines.extend(
        [
            "## 限制与最终警告",
            "",
            "- calibration 仅有 8 名 MSI-H，经验灵敏度以 12.5 个百分点"
            "跳变；阈值及其排序不稳定。",
            "- 超参数搜索分数是在用于选择候选的同一 modeling 折上计算，"
            "具有选择偏倚，不是外部泛化估计。",
            "- 最终化复跑不是新的外层验证；search/refit 差异反映随机性，"
            "不应挑选其中较好的数字报告。",
            "- TEST 已被旧实验查看；模型选择和阈值策略选择均只能作"
            "探索性讨论。",
            "- 当前 bootstrap 区间不包含重新训练、超参数搜索、Platt "
            "校准和阈值选择的不确定性。",
            "- raw accuracy 在类别不平衡下可由全阴性退化解取得高值，"
            "必须与 balanced accuracy、敏感度、特异度和混淆矩阵共同"
            "解读。",
            "- 模型不能替代 MMR-IHC、MSI-PCR 或 NGS。",
            "",
            "详细、机器可读的全部工作点见 "
            "`operating_point_analysis.json`。",
        ]
    )
    return "\n".join(lines) + "\n"


def _prepare_finalized_payloads(
    output: Path,
    legacy: Path,
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, Any],
    str,
]:
    experiment = _read_json(output / "experiment_results.json")
    search_payload = _read_json(output / "hyperparameter_search.json")
    results = experiment.get("results")
    if not isinstance(results, list):
        raise ValueError("experiment_results.json has no results list")
    by_model = {
        result.get("model"): result
        for result in results
        if isinstance(result, dict)
    }
    if set(by_model) != set(MODEL_NAMES):
        raise ValueError(
            "experiment_results.json does not contain exactly both models"
        )

    enriched_results = {
        model_name: _enrich_result_scores(
            by_model[model_name],
            search_payload,
        )
        for model_name in MODEL_NAMES
    }
    finalized_experiment = copy.deepcopy(experiment)
    finalized_experiment["results"] = [
        enriched_results[result["model"]]
        for result in results
    ]
    finalized_experiment["report_finalization"] = {
        "search_refit_scores_separated": True,
        "operating_point_analysis": "operating_point_analysis.json",
        "report_scope": (
            "post-hoc exploratory; legacy TEST had already been viewed"
        ),
    }

    operating_analysis = _build_operating_point_analysis(output, legacy)
    report = _render_report(
        output,
        legacy,
        finalized_experiment,
        operating_analysis,
    )
    return (
        finalized_experiment,
        enriched_results,
        operating_analysis,
        report,
    )


def finalize(
    output: Path,
    legacy: Path,
    *,
    dry_run: bool,
) -> dict[str, Any]:
    output = output.resolve()
    legacy = legacy.resolve()
    if output == legacy:
        raise ValueError("--output and --legacy must be different")
    if not output.is_dir():
        raise NotADirectoryError(output)
    if not legacy.is_dir():
        raise NotADirectoryError(legacy)

    (
        experiment,
        enriched_results,
        operating_analysis,
        report,
    ) = _prepare_finalized_payloads(output, legacy)

    summary = {
        "output": str(output),
        "legacy": str(legacy),
        "dry_run": dry_run,
        "models": list(MODEL_NAMES),
        "operating_point_policies": list(TARGET_POLICIES)
        + list(OBJECTIVE_POLICIES),
        "would_update": [
            "experiment_results.json",
            "run_metadata.json",
            "mean_pool_logistic/results.json",
            "gated_attention_mil/results.json",
            "operating_point_analysis.json",
            "REPORT.md",
        ],
    }
    if dry_run:
        return summary

    _write_json(output / "experiment_results.json", experiment)
    _write_json(output / "run_metadata.json", experiment)
    for model_name in MODEL_NAMES:
        _write_json(
            output / model_name / "results.json",
            enriched_results[model_name],
        )
    _write_json(
        output / "operating_point_analysis.json",
        operating_analysis,
    )
    _atomic_write_text(output / "REPORT.md", report)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Finalize the optimized TCGA CRC MSI experiment report without "
            "retraining. The operation is deterministic and idempotent."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/tcga_crc_msi_optimized"),
        help="Optimized experiment directory to finalize.",
    )
    parser.add_argument(
        "--legacy",
        type=Path,
        default=Path("artifacts/tcga_crc_msi"),
        help="Legacy experiment directory used for same-policy comparisons.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the planned updates without writing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = finalize(
        args.output,
        args.legacy,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
