from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

import build_optimized_html_report_base as implementation
from crc_msi.metrics_protocol import binary_metrics, threshold_at_sensitivity


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "artifacts" / "tcga_crc_msi_optimized"
LEGACY_RESULT_DIR = ROOT / "artifacts" / "tcga_crc_msi"
DEFAULT_OUTPUT = ROOT / "artifacts" / "tcga_crc_msi_optimized_html_report"


def _metric_subset(metrics: dict[str, Any]) -> dict[str, Any]:
    names = (
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "tp",
        "fp",
        "tn",
        "fn",
        "threshold",
    )
    return {name: metrics[name] for name in names}


def _metric_delta(
    optimized: dict[str, Any], legacy: dict[str, Any]
) -> dict[str, float]:
    names = (
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "f1",
    )
    return {
        name: float(optimized[name] - legacy[name]) for name in names
    }


def comparison_context(experiment: dict[str, Any]) -> dict[str, Any]:
    """Create like-for-like MIL comparisons without threshold-policy mixing."""
    legacy_rows = implementation.base.read_csv(
        LEGACY_RESULT_DIR
        / "gated_attention_mil"
        / "patient_predictions.csv"
    )
    calibration_rows = [
        row for row in legacy_rows if row["split"] == "calibration_holdout"
    ]
    test_rows = [
        row for row in legacy_rows if row["split"] == "predefined_test"
    ]
    calibration_labels = np.asarray(
        [int(row["label"]) for row in calibration_rows], dtype=np.int64
    )
    calibration_probabilities = np.asarray(
        [float(row["probability"]) for row in calibration_rows],
        dtype=np.float64,
    )
    test_labels = np.asarray(
        [int(row["label"]) for row in test_rows], dtype=np.int64
    )
    test_probabilities = np.asarray(
        [float(row["probability"]) for row in test_rows], dtype=np.float64
    )
    threshold_875 = threshold_at_sensitivity(
        calibration_labels,
        calibration_probabilities,
        target_sensitivity=0.875,
    )
    legacy_same_policy = asdict(
        binary_metrics(test_labels, test_probabilities, threshold_875)
    )
    legacy_result = implementation.base.read_json(
        LEGACY_RESULT_DIR / "gated_attention_mil" / "results.json"
    )
    optimized_result = next(
        result
        for result in experiment["results"]
        if result["model"] == "gated_attention_mil"
    )
    optimized_same_policy = optimized_result["predefined_test_metrics"]
    legacy_high = legacy_result["predefined_test_metrics"]
    optimized_high = optimized_result[
        "secondary_high_sensitivity_operating_point"
    ]["predefined_test_metrics"]
    return {
        "note": (
            "Like-for-like descriptive MIL comparisons. The legacy primary "
            "0.95 result must not be directly compared with the optimized "
            "primary 0.875 result as a parameter-only effect."
        ),
        "mil": {
            "samePolicy875": {
                "policy": "calibration sensitivity >= 0.875",
                "legacy": _metric_subset(legacy_same_policy),
                "optimized": _metric_subset(optimized_same_policy),
                "delta": _metric_delta(
                    optimized_same_policy, legacy_same_policy
                ),
            },
            "highSensitivity095": {
                "policy": "calibration sensitivity >= 0.95",
                "legacy": _metric_subset(legacy_high),
                "optimized": _metric_subset(optimized_high),
                "delta": _metric_delta(optimized_high, legacy_high),
            },
        },
    }


_original_enrich_report_data = implementation._enrich_report_data


def _enrich_report_data(output_dir: Path) -> dict[str, Any]:
    data = _original_enrich_report_data(output_dir)
    experiment = implementation.base.read_json(
        RESULT_DIR / "experiment_results.json"
    )
    data["comparisonContext"] = comparison_context(experiment)
    implementation._write_report_data(
        output_dir / "data" / "report-data.js", data
    )
    return data


_original_rewrite_app = implementation._rewrite_app


def _rewrite_app(path: Path) -> None:
    _original_rewrite_app(path)
    content = path.read_text(encoding="utf-8")
    old = """    const legacyMilDelta =
      data.optimizationComparison?.models?.gated_attention_mil?.delta;
    const legacyText = legacyMilDelta
      ? `相对旧版 MIL，本次准确率变化 ${formatSigned(legacyMilDelta.accuracy)}, ` +
        `特异度变化 ${formatSigned(legacyMilDelta.specificity)}, ` +
        `灵敏度变化 ${formatSigned(legacyMilDelta.sensitivity)}。`
      : "";
    elements.mainFinding.textContent =
      `参数候选仅使用 ${modeling.patients} 名建模患者选择；在 ${test.patients} 名 ` +
      `TEST 患者上，优化 MIL 的准确率为 ${formatPercent(milMetrics.accuracy)}，` +
      `优化基线为 ${formatPercent(baselineMetrics.accuracy)}。` +
      `两者 AUROC 差为 ${formatSigned(auc.value)}（95% CI ` +
      `${formatSigned(auc.lower)} 至 ${formatSigned(auc.upper)}），AUPRC 差为 ` +
      `${formatSigned(auprc.value)}（${formatSigned(auprc.lower)} 至 ` +
      `${formatSigned(auprc.upper)}）。${legacyText}` +
      "TEST 已在旧实验中查看，以上仅作事后描述，不能解释为新的独立验证。";
"""
    new = """    const samePolicy = data.comparisonContext?.mil?.samePolicy875;
    const highSensitivity = data.comparisonContext?.mil?.highSensitivity095;
    const legacyText = samePolicy && highSensitivity
      ? `在相同 calibration sensitivity ≥ 0.875 规则下，旧版与优化 MIL 的` +
        `准确率为 ${formatPercent(samePolicy.legacy.accuracy)} → ` +
        `${formatPercent(samePolicy.optimized.accuracy)}，平衡准确率为 ` +
        `${formatPercent(samePolicy.legacy.balanced_accuracy)} → ` +
        `${formatPercent(samePolicy.optimized.balanced_accuracy)}，灵敏度为 ` +
        `${formatPercent(samePolicy.legacy.sensitivity)} → ` +
        `${formatPercent(samePolicy.optimized.sensitivity)}，特异度为 ` +
        `${formatPercent(samePolicy.legacy.specificity)} → ` +
        `${formatPercent(samePolicy.optimized.specificity)}。` +
        `在 0.95 高敏规则下，准确率为 ` +
        `${formatPercent(highSensitivity.legacy.accuracy)} → ` +
        `${formatPercent(highSensitivity.optimized.accuracy)}。`
      : "";
    elements.mainFinding.textContent =
      `参数候选仅使用 ${modeling.patients} 名建模患者选择。${legacyText}` +
      "旧版主结果采用 0.95、优化主结果采用 0.875，二者不可直接归因于参数本身。" +
      `本次优化 MIL 与优化基线的 AUROC 差为 ${formatSigned(auc.value)}` +
      `（95% CI ${formatSigned(auc.lower)} 至 ${formatSigned(auc.upper)}），` +
      `AUPRC 差为 ${formatSigned(auprc.value)}` +
      `（${formatSigned(auprc.lower)} 至 ${formatSigned(auprc.upper)}）。` +
      "TEST 已在旧实验中查看，以上仅作事后描述，不能解释为新的独立验证。";
"""
    if old not in content:
        raise RuntimeError("Optimized main-finding source block was not found")
    path.write_text(content.replace(old, new), encoding="utf-8")


implementation._enrich_report_data = _enrich_report_data
implementation._rewrite_app = _rewrite_app


def build_report(output_dir: Path) -> dict[str, Any]:
    return implementation.build_report(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the portable optimized TCGA-CRC-DX HTML report."
        )
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    output = arguments.output
    if not output.is_absolute():
        output = ROOT / output
    result = build_report(output.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
