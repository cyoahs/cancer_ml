from __future__ import annotations

from pathlib import Path
from typing import Any

import build_optimized_html_report_context as context


ROOT = context.ROOT
DEFAULT_OUTPUT = context.DEFAULT_OUTPUT
RESULT_DIR = context.RESULT_DIR


_original_enrich = context.implementation._enrich_report_data


def _enrich_report_data(output_dir: Path) -> dict[str, Any]:
    data = _original_enrich(output_dir)
    experiment = context.implementation.base.read_json(
        RESULT_DIR / "experiment_results.json"
    )
    search = context.implementation.base.read_json(
        RESULT_DIR / "hyperparameter_search.json"
    )
    result_by_model = {
        result["model"]: result for result in experiment["results"]
    }
    search_scores = {
        "baseline": search["mean_pool_logistic"]["top_candidates"][0]["score"],
        "mil": search["gated_attention_mil"]["stage_two_candidates"][0][
            "score"
        ],
    }
    refit_scores = {}
    for report_key, model_id in (
        ("baseline", "mean_pool_logistic"),
        ("mil", "gated_attention_mil"),
    ):
        model = data["models"][report_key]
        misleading = model.pop("modeling_oof_selection_score", None)
        if misleading is None:
            misleading = result_by_model[model_id][
                "modeling_oof_selection_score"
            ]
        model["modeling_oof_refit_score"] = misleading
        refit_scores[report_key] = misleading
    data["optimization"].update(
        {
            "searchScores": search_scores,
            "refitScores": refit_scores,
            "scoreSemantics": (
                "searchScores determined candidate selection. refitScores "
                "come from the frozen configuration rerun with a different "
                "seed and were not used for candidate selection."
            ),
        }
    )
    context.implementation._write_report_data(
        output_dir / "data" / "report-data.js", data
    )
    return data


_original_rewrite_app = context.implementation._rewrite_app


def _rewrite_app(path: Path) -> None:
    _original_rewrite_app(path)
    content = path.read_text(encoding="utf-8")
    old = (
        "    elements.mainFinding.textContent =\n"
        "      `参数候选仅使用 ${modeling.patients} 名建模患者选择。${legacyText}` +\n"
    )
    new = (
        "    const milSearchScore = data.optimization.searchScores.mil;\n"
        "    const milRefitScore = data.optimization.refitScores.mil;\n"
        "    elements.mainFinding.textContent =\n"
        "      `参数候选仅使用 ${modeling.patients} 名建模患者选择。${legacyText}` +\n"
        "      `MIL 真正用于选参的 OOF AUPRC/AUROC 为 ` +\n"
        "      `${formatNumber(milSearchScore.auprc)}/${formatNumber(milSearchScore.auroc)}；` +\n"
        "      `冻结参数换随机种子重拟合后的 OOF AUPRC/AUROC 为 ` +\n"
        "      `${formatNumber(milRefitScore.auprc)}/${formatNumber(milRefitScore.auroc)}，` +\n"
        "      `后者是 refit score，不是选参依据。` +\n"
    )
    if old not in content:
        raise RuntimeError("Score-semantics insertion point was not found")
    path.write_text(content.replace(old, new), encoding="utf-8")


_original_write_readme = context.implementation._write_readme


def _write_readme(output_dir: Path) -> None:
    _original_write_readme(output_dir)
    path = output_dir / "README.txt"
    content = path.read_text(encoding="utf-8")
    content += (
        "\n选参分数说明：\n"
        "- hyperparameter_search.json 中 stage_two_candidates[0].score 才是 "
        "MIL 的真实选参分数（OOF AUPRC 0.433819、AUROC 0.759008）。\n"
        "- 冻结配置换随机种子重拟合的 OOF AUPRC 0.405629、AUROC 0.764090 "
        "属于 refit score，不是选参依据。\n"
        "- 旧版主工作点为 calibration sensitivity ≥0.95，优化版主工作点为 "
        "≥0.875；跨策略的准确率变化不能归因于模型参数本身。\n"
    )
    path.write_text(content, encoding="utf-8")


context.implementation._enrich_report_data = _enrich_report_data
context.implementation._rewrite_app = _rewrite_app
context.implementation._write_readme = _write_readme


def build_report(output_dir: Path) -> dict[str, Any]:
    return context.build_report(output_dir)


def main() -> None:
    context.main()


if __name__ == "__main__":
    main()
