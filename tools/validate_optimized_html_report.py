from __future__ import annotations

import json
from pathlib import Path

import validate_optimized_html_report_current_docs as implementation


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "artifacts" / "tcga_crc_msi_optimized"
validator = implementation.validator
_base_validate_data = implementation._base_validate_data


def validate_data(report_dir: Path, data: dict) -> dict:
    summary = _base_validate_data(report_dir, data)
    documents = report_dir / "documents"

    operating_path = documents / "operating_point_analysis.json"
    if not operating_path.is_file():
        raise AssertionError("Operating-point analysis is missing")
    operating = json.loads(operating_path.read_text(encoding="utf-8"))
    warning = operating.get("policy_level_post_hoc_warning", "")
    if (
        operating.get("schema_version") != 1
        or operating.get("selection_guardrail")
        != "No predefined_test label or metric is used to calculate any threshold."
        or "TEST had already been viewed" not in warning
        or "policy-level leakage" not in warning
        or set(operating.get("datasets", {})) != {"legacy", "optimized"}
    ):
        raise AssertionError("Operating-point analysis metadata differs")

    experiment = json.loads(
        (documents / "experiment_results.json").read_text(encoding="utf-8")
    )
    finalization = experiment.get("report_finalization", {})
    if (
        finalization.get("search_refit_scores_separated") is not True
        or finalization.get("operating_point_analysis")
        != "operating_point_analysis.json"
        or "post-hoc" not in finalization.get("report_scope", "")
    ):
        raise AssertionError("Final report metadata differs")
    for result in experiment["results"]:
        if "modeling_oof_selection_score" in result:
            raise AssertionError(
                f"Legacy selection-score key remains: {result['model']}"
            )
        if (
            "modeling_oof_search_score" not in result
            or "modeling_oof_refit_score" not in result
        ):
            raise AssertionError(
                f"Search/refit score is missing: {result['model']}"
            )

    for name in ("REPORT.md", "VALIDATION.md"):
        packaged = (documents / name).read_text(encoding="utf-8")
        current = (RESULT_DIR / name).read_text(encoding="utf-8")
        if packaged != current:
            raise AssertionError(f"Packaged {name} is not the final version")

    summary["operatingPointAnalysis"] = operating_path.name
    summary["searchRefitScoresSeparated"] = True
    summary["finalDocumentsCurrent"] = True
    return summary


validator.validate_data = validate_data


def main() -> None:
    implementation.main()


if __name__ == "__main__":
    main()
