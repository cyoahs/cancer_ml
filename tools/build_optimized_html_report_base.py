from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path, PureWindowsPath
from typing import Any

import build_offline_html_report as base


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "artifacts" / "tcga_crc_msi_optimized"
DEFAULT_OUTPUT = ROOT / "artifacts" / "tcga_crc_msi_optimized_html_report"
DATA_PREFIX = "window.REPORT_DATA = "


def _configure_base_builder() -> None:
    """Point the proven portable-report builder at the optimized artifacts."""
    base.RESULT_DIR = RESULT_DIR
    base.MODEL_FILES = {
        "baseline": RESULT_DIR
        / "mean_pool_logistic"
        / "patient_predictions.csv",
        "mil": RESULT_DIR
        / "gated_attention_mil"
        / "patient_predictions.csv",
    }
    base.ATTENTION_PATH = (
        RESULT_DIR
        / "gated_attention_mil"
        / "test_attention_top_tiles_exploratory.csv"
    )


def _replace_required(content: str, old: str, new: str, *, source: str) -> str:
    if old not in content:
        raise RuntimeError(f"Expected text was not found in {source}: {old!r}")
    return content.replace(old, new)


def _rewrite_index(path: Path) -> None:
    content = path.read_text(encoding="utf-8")
    replacements = {
        "<title>TCGA-CRC-DX 患者级 MSI-H 预测实验报告</title>": (
            "<title>TCGA-CRC-DX MSI-H 参数优化报告（事后探索）</title>"
        ),
        (
            '<meta name="description" content="可离线查阅、筛选和预览患者结果的 '
            'TCGA-CRC-DX MSI-H 预测实验报告">'
        ): (
            '<meta name="description" content="可离线查阅、筛选和预览患者结果的 '
            'TCGA-CRC-DX MSI-H 参数优化与事后探索报告">'
        ),
        "TCGA-CRC-DX · PATIENT-LEVEL MSI-H": (
            "TCGA-CRC-DX · POST-HOC PARAMETER OPTIMIZATION"
        ),
        "<h1>结直肠癌病理图像<br><span>机器学习实验报告</span></h1>": (
            "<h1>结直肠癌病理图像<br><span>参数优化与事后探索报告</span></h1>"
        ),
        (
            "从宏观判别与校准指标，到 423 名患者的双模型预测、样本图块和注意力预览。\n"
            "        报告完全离线运行，可随文件夹整体复制。"
        ): (
            "呈现建模集内参数搜索后冻结模型的宏观指标、423 名患者预测、样本图块与注意力预览。\n"
            "        TEST 已在旧实验中查看，因此本报告属于事后探索，不构成新的独立验证。"
        ),
        "<span>患者级无泄漏</span>": "<span>建模集内选参</span>",
        "<span>锁定 TEST</span>": "<span>TEST 已历史查看</span>",
        "<span>两模型对照</span>": "<span>优化双模型对照</span>",
        "<h3>主模型提高召回，但没有证明整体优于基线</h3>": (
            "<h3>参数优化改善部分指标，但不构成独立验证证据</h3>"
        ),
        "<h2 id=\"models-title\">锁定 TEST 模型表现</h2>": (
            "<h2 id=\"models-title\">事后探索 TEST 模型表现</h2>"
        ),
        (
            "<p>工作点由独立校准集确定；括号内区间为患者级分层 bootstrap 95% CI。</p>"
        ): (
            "<p>候选参数仅由建模患者选择，工作点由独立校准集确定；"
            "区间为患者级分层 bootstrap 95% CI。</p>"
        ),
        "<h3>内部测试，不是外部临床验证</h3>": (
            "<h3>事后探索，不是新的锁定验证</h3>"
        ),
        (
            "<p>TEST 是数据发布者预定义的 TCGA 患者集，不能替代本院连续病例的"
            "锁定外部测试。</p>"
        ): (
            "<p>该 TEST 已在旧版实验中查看；本次选参虽未读取 TEST，结果仍应视为"
            "事后探索，且不能替代独立外部验证。</p>"
        ),
        (
            "<span>TCGA-CRC-DX MSI-H 机器学习实验 · 离线便携报告</span>"
        ): (
            "<span>TCGA-CRC-DX MSI-H 参数优化 · 事后探索离线报告</span>"
        ),
    }
    for old, new in replacements.items():
        content = _replace_required(content, old, new, source=str(path))
    path.write_text(content, encoding="utf-8")


def _rewrite_app(path: Path) -> None:
    content = path.read_text(encoding="utf-8")
    format_anchor = (
        "  const formatNumber = (value, digits = 3) =>\n"
        "    Number(value).toFixed(digits);\n"
    )
    format_replacement = (
        format_anchor
        + "  const formatSigned = (value, digits = 3) => {\n"
        + "    const number = Number(value);\n"
        + "    return `${number >= 0 ? \"+\" : \"\"}${number.toFixed(digits)}`;\n"
        + "  };\n"
    )
    content = _replace_required(
        content, format_anchor, format_replacement, source=str(path)
    )

    old_finding = """    const auc = data.comparison.auroc;
    const auprc = data.comparison.auprc;
    elements.mainFinding.textContent =
      `在相同 142 名 TEST 患者上，MIL 相对基线的 AUROC 差为 ` +
      `${formatNumber(auc.value)}（95% CI ${formatNumber(auc.lower)} 至 ` +
      `${formatNumber(auc.upper)}），AUPRC 差为 ${formatNumber(auprc.value)}` +
      `（${formatNumber(auprc.lower)} 至 ${formatNumber(auprc.upper)}）。` +
      "两个区间均跨越 0；MIL 的灵敏度更高，但特异度明显更低。";
"""
    new_finding = """    const auc = data.comparison.auroc;
    const auprc = data.comparison.auprc;
    const baselineMetrics = data.models.baseline.predefined_test_metrics;
    const milMetrics = data.models.mil.predefined_test_metrics;
    const legacyMilDelta =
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
    content = _replace_required(
        content, old_finding, new_finding, source=str(path)
    )

    content = _replace_required(
        content,
        '[data.models.baseline, "baseline", "基线"],\n'
        '      [data.models.mil, "primary", "主模型"],',
        '[data.models.baseline, "baseline", "优化基线"],\n'
        '      [data.models.mil, "primary", "优化 MIL"],',
        source=str(path),
    )

    old_comparison = """    const auc = data.comparison.auroc;
    const auprc = data.comparison.auprc;
    elements.comparisonStrip.innerHTML = `
      <div>
        <span>MIL − 基线 · AUROC</span>
        <strong>${formatNumber(auc.value)}</strong>
        <span>95% CI ${formatNumber(auc.lower)}–${formatNumber(auc.upper)}</span>
      </div>
      <div>
        <span>MIL − 基线 · AUPRC</span>
        <strong>+${formatNumber(auprc.value)}</strong>
        <span>95% CI ${formatNumber(auprc.lower)}–${formatNumber(auprc.upper)}</span>
      </div>
      <div class="comparison-strip__note">
        配对 bootstrap 区间均跨越 0，不能据此宣称主模型优于基线。
      </div>
    `;
"""
    new_comparison = """    const auc = data.comparison.auroc;
    const auprc = data.comparison.auprc;
    const bothCrossZero =
      auc.lower <= 0 && auc.upper >= 0 &&
      auprc.lower <= 0 && auprc.upper >= 0;
    const comparisonNote = bothCrossZero
      ? "两项配对 bootstrap 区间均跨越 0，不能据此宣称优化 MIL 优于优化基线。"
      : "区间解释仅适用于本次事后探索性 TEST 描述，不能替代独立验证。";
    elements.comparisonStrip.innerHTML = `
      <div>
        <span>优化 MIL − 优化基线 · AUROC</span>
        <strong>${formatSigned(auc.value)}</strong>
        <span>95% CI ${formatSigned(auc.lower)}–${formatSigned(auc.upper)}</span>
      </div>
      <div>
        <span>优化 MIL − 优化基线 · AUPRC</span>
        <strong>${formatSigned(auprc.value)}</strong>
        <span>95% CI ${formatSigned(auprc.lower)}–${formatSigned(auprc.upper)}</span>
      </div>
      <div class="comparison-strip__note">${comparisonNote}</div>
    `;
"""
    content = _replace_required(
        content, old_comparison, new_comparison, source=str(path)
    )

    init_anchor = '  const data = window.REPORT_DATA;\n'
    content = _replace_required(
        content,
        init_anchor,
        init_anchor
        + "  if (data?.meta?.title) document.title = data.meta.title;\n",
        source=str(path),
    )
    path.write_text(content, encoding="utf-8")


def _load_report_data(path: Path) -> dict[str, Any]:
    payload = path.read_text(encoding="utf-8")
    if not payload.startswith(DATA_PREFIX) or not payload.rstrip().endswith(";"):
        raise RuntimeError(f"Invalid report data wrapper: {path}")
    return json.loads(payload[len(DATA_PREFIX) :].strip()[:-1])


def _write_report_data(path: Path, data: dict[str, Any]) -> None:
    payload = DATA_PREFIX + json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ) + ";\n"
    path.write_text(payload, encoding="utf-8")


def _enrich_report_data(output_dir: Path) -> dict[str, Any]:
    path = output_dir / "data" / "report-data.js"
    data = _load_report_data(path)
    experiment = base.read_json(RESULT_DIR / "experiment_results.json")
    optimization = base.read_json(RESULT_DIR / "optimization_comparison.json")
    search = base.read_json(RESULT_DIR / "hyperparameter_search.json")
    data["meta"].update(
        {
            "title": "TCGA-CRC-DX MSI-H 参数优化报告（事后探索）",
            "analysisType": experiment.get(
                "analysis_type", "post_hoc_hyperparameter_optimization"
            ),
            "postHoc": True,
            "testPreviouslyViewed": True,
            "thresholdTargetSensitivity": experiment["target_sensitivity"],
            "highSensitivityOperatingPoint": experiment.get(
                "high_sensitivity_operating_point"
            ),
            "dataNote": (
                "参数候选仅由 modeling 患者交叉验证选择；calibration 仅用于 "
                "Platt 校准和工作点，搜索阶段未加载 TEST。由于旧实验已经查看过 "
                "TEST，本报告属于事后探索，不构成新的独立验证。"
            ),
        }
    )
    data["optimizationComparison"] = optimization
    data["optimization"] = {
        "protocol": search["protocol"],
        "selectedHyperparameters": experiment["selected_hyperparameters"],
        "baselineCandidateCount": search["mean_pool_logistic"][
            "candidate_count"
        ],
        "milStageOneCandidateCount": len(
            search["gated_attention_mil"]["stage_one_candidates"]
        ),
        "milStageTwoCandidateCount": len(
            search["gated_attention_mil"]["stage_two_candidates"]
        ),
    }
    _write_report_data(path, data)
    return data


def _portable_path_text(value: str) -> str:
    """Remove host-specific filesystem roots while retaining provenance."""
    root_windows = str(PureWindowsPath(ROOT))
    root_posix = ROOT.as_posix()
    normalized = value
    for prefix in (root_windows, root_windows.replace("\\", "/"), root_posix):
        if normalized.lower().startswith(prefix.lower()):
            relative = normalized[len(prefix) :].lstrip("\\/")
            return relative.replace("\\", "/") or "."

    if re.match(r"^[A-Za-z]:[\\/]", normalized):
        name = PureWindowsPath(normalized).name
        return f"<local-path>/{name}" if name else "<local-path>"

    # Handle an absolute path embedded in otherwise explanatory prose.
    drive_path = re.compile(r"(?i)\b[A-Z]:[\\/][^\s,;\"'`<>|]+")

    def replace_embedded(match: re.Match[str]) -> str:
        token = match.group(0).rstrip("。；，、)]}")
        suffix = match.group(0)[len(token) :]
        return _portable_path_text(token) + suffix

    return drive_path.sub(replace_embedded, normalized)


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, str):
        return _portable_path_text(value)
    return value


def _sanitize_json_file(path: Path) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps(
            _sanitize_json(value),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _sanitize_csv_file(path: Path) -> None:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    if fieldnames is None:
        raise RuntimeError(f"CSV has no header: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: _portable_path_text(value) for key, value in row.items()}
            )


def _sanitize_text_file(path: Path) -> None:
    path.write_text(
        _portable_path_text(path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )


def _copy_and_sanitize_documents(output_dir: Path) -> None:
    documents = output_dir / "documents"
    additional = {
        "run_metadata.json": RESULT_DIR / "run_metadata.json",
        "hyperparameter_search.json": RESULT_DIR / "hyperparameter_search.json",
        "optimization_comparison.json": (
            RESULT_DIR / "optimization_comparison.json"
        ),
    }
    for name, source in additional.items():
        target = documents / name
        target.write_bytes(source.read_bytes())

    for path in sorted(documents.iterdir()):
        if path.suffix.lower() == ".json":
            _sanitize_json_file(path)
        elif path.suffix.lower() == ".csv":
            _sanitize_csv_file(path)
        elif path.suffix.lower() in {".md", ".txt"}:
            _sanitize_text_file(path)


def _write_readme(output_dir: Path) -> None:
    content = """TCGA-CRC-DX MSI-H 参数优化离线报告（事后探索）
===================================================

使用方法：
1. 保持本文件夹结构不变。
2. 双击 index.html。
3. 使用当前版本的 Chrome、Edge、Firefox 或 Safari 查看。

本报告不需要联网、本地服务器或额外软件。所有网页运行资源、诊断图、
患者预览图和结构化结果均使用相对路径，可随整个文件夹复制。

重要说明：
- 参数候选仅使用 225 名 modeling 患者的交叉验证结果选择。
- 56 名 calibration 患者仅用于 Platt 校准与工作点选择。
- 参数搜索阶段未加载 TEST；但旧版实验已经查看过同一 TEST，因此本报告
  属于事后探索，不能当作新的独立验证。
- 默认浏览 TEST；modeling 显示未阈值化 OOF 概率。
- 预览图与 MIL 注意力仅供质量控制和假设生成，不能替代病理或分子检测。
"""
    (output_dir / "README.txt").write_text(content, encoding="utf-8")


def _write_file_manifest(output_dir: Path, generated_at: str) -> int:
    entries: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "file-manifest.json":
            entries.append(
                {
                    "path": path.relative_to(output_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": base.sha256(path),
                }
            )
    (output_dir / "file-manifest.json").write_text(
        json.dumps(
            {"generatedAt": generated_at, "files": entries},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return len(entries) + 1


def build_report(output_dir: Path) -> dict[str, Any]:
    _configure_base_builder()
    base.build_report(output_dir)
    _rewrite_index(output_dir / "index.html")
    _rewrite_app(output_dir / "assets" / "app.js")
    data = _enrich_report_data(output_dir)
    _copy_and_sanitize_documents(output_dir)
    _write_readme(output_dir)
    file_count = _write_file_manifest(
        output_dir, data["meta"]["generatedAt"]
    )
    return {
        "output": str(output_dir),
        "patients": len(data["patients"]),
        "thumbnails": sum(
            len(patient["gallery"]) for patient in data["patients"]
        ),
        "files": file_count,
        "bytes": sum(
            path.stat().st_size
            for path in output_dir.rglob("*")
            if path.is_file()
        ),
        "analysisType": data["meta"]["analysisType"],
        "postHoc": data["meta"]["postHoc"],
    }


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
