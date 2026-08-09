from __future__ import annotations

from pathlib import Path

import validate_optimized_html_report_base as validator


def _close(actual: float, expected: float, tolerance: float = 1e-12) -> bool:
    return abs(actual - expected) <= tolerance


def validate_frontend(report_dir: Path, data: dict) -> None:
    index = (report_dir / "index.html").read_text(encoding="utf-8")
    app = (report_dir / "assets" / "app.js").read_text(encoding="utf-8")
    required_index = (
        "参数优化与事后探索报告",
        "TEST 已历史查看",
        "参数优化改善部分指标，但不构成独立验证证据",
        "事后探索 TEST 模型表现",
    )
    for phrase in required_index:
        if phrase not in index:
            raise AssertionError(f"Optimized HTML marker is missing: {phrase}")
    required_app = (
        "formatSigned",
        "参数候选仅使用",
        "旧版与优化 MIL",
        "不能据此宣称优化 MIL 优于优化基线",
        "真正用于选参",
        "refit score，不是选参依据",
    )
    for phrase in required_app:
        if phrase not in app:
            raise AssertionError(f"Optimized app marker is missing: {phrase}")
    forbidden_old = (
        "主模型提高召回",
        "MIL 的灵敏度更高，但特异度明显更低",
        "<strong>+${formatNumber(auprc.value)}</strong>",
    )
    for phrase in forbidden_old:
        if phrase in index or phrase in app:
            raise AssertionError(f"Legacy hard-coded conclusion remains: {phrase}")
    if (
        data["meta"]["title"]
        != "TCGA-CRC-DX MSI-H 参数优化报告（事后探索）"
        or data["meta"]["analysisType"]
        != "post_hoc_hyperparameter_optimization"
        or data["meta"]["postHoc"] is not True
        or data["meta"]["testPreviouslyViewed"] is not True
    ):
        raise AssertionError("Post-hoc optimization metadata is incomplete")

    same = data["comparisonContext"]["mil"]["samePolicy875"]
    high = data["comparisonContext"]["mil"]["highSensitivity095"]
    expected = (
        (same["legacy"]["accuracy"], 0.6408450704225352),
        (same["legacy"]["balanced_accuracy"], 0.6908697363242817),
        (same["legacy"]["sensitivity"], 0.7619047619047619),
        (same["legacy"]["specificity"], 0.6198347107438017),
        (same["optimized"]["accuracy"], 0.7183098591549296),
        (same["optimized"]["balanced_accuracy"], 0.7166469893742622),
        (same["optimized"]["sensitivity"], 0.7142857142857143),
        (same["optimized"]["specificity"], 0.71900826446281),
        (high["legacy"]["accuracy"], 0.4507042253521127),
        (high["optimized"]["accuracy"], 0.6267605633802817),
    )
    if any(not _close(actual, wanted) for actual, wanted in expected):
        raise AssertionError("Like-for-like MIL comparison values differ")

    optimization = data["optimization"]
    search_score = optimization["searchScores"]["mil"]
    refit_score = optimization["refitScores"]["mil"]
    if (
        not _close(search_score["auprc"], 0.43381906217041555)
        or not _close(search_score["auroc"], 0.759008315368032)
        or not _close(refit_score["auprc"], 0.4056294501904578)
        or not _close(refit_score["auroc"], 0.7640899291653834)
    ):
        raise AssertionError("MIL search/refit score semantics differ")
    for model_key in ("baseline", "mil"):
        model = data["models"][model_key]
        if "modeling_oof_selection_score" in model:
            raise AssertionError(
                f"Misnamed selection score remains in report model: {model_key}"
            )
        if "modeling_oof_refit_score" not in model:
            raise AssertionError(f"Refit score is missing: {model_key}")


validator.validate_frontend = validate_frontend


def main() -> None:
    validator.main()


if __name__ == "__main__":
    main()
