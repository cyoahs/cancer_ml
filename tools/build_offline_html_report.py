from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = ROOT / "tools" / "offline_report"
RESULT_DIR = ROOT / "artifacts" / "tcga_crc_msi"
MANIFEST_PATH = ROOT / "data" / "manifests" / "tiles.csv"
DATASET_SUMMARY_PATH = ROOT / "data" / "manifests" / "dataset_summary.json"

MODEL_FILES = {
    "baseline": RESULT_DIR / "mean_pool_logistic" / "patient_predictions.csv",
    "mil": RESULT_DIR / "gated_attention_mil" / "patient_predictions.csv",
}
ATTENTION_PATH = (
    RESULT_DIR
    / "gated_attention_mil"
    / "test_attention_top_tiles_exploratory.csv"
)

SPLIT_LABELS = {
    "modeling_oof": "建模集 OOF",
    "calibration_holdout": "独立校准集",
    "predefined_test": "锁定 TEST",
}

MODEL_LABELS = {
    "mean_pool_logistic": "Inception-v3 + 均值池化逻辑回归",
    "gated_attention_mil": "Inception-v3 + 门控注意力 MIL",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def nullable_float(value: str) -> float | None:
    return float(value) if value.strip() else None


def nullable_int(value: str) -> int | None:
    return int(value) if value.strip() else None


def classification_outcome(label: int, prediction: int | None) -> str:
    if prediction is None:
        return "unthresholded"
    if label == 1 and prediction == 1:
        return "TP"
    if label == 0 and prediction == 1:
        return "FP"
    if label == 0 and prediction == 0:
        return "TN"
    return "FN"


def parse_prediction(row: dict[str, str]) -> dict[str, Any]:
    probability = float(row["probability"])
    threshold = nullable_float(row["threshold"])
    prediction = nullable_int(row["prediction"])
    return {
        "logit": float(row["logit"]),
        "probability": probability,
        "probabilityRole": row["probability_role"],
        "threshold": threshold,
        "prediction": prediction,
        "outcome": classification_outcome(int(row["label"]), prediction),
        "outerFold": nullable_int(row["outer_fold"]),
    }


def evenly_spaced(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    if len(rows) <= count:
        return rows.copy()
    if count == 1:
        return [rows[len(rows) // 2]]
    indices = {
        round(index * (len(rows) - 1) / (count - 1))
        for index in range(count)
    }
    return [rows[index] for index in sorted(indices)]


def representative_tiles(
    rows: list[dict[str, str]], count: int = 4
) -> list[dict[str, str]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            row["slide_id"],
            int(row["y"]),
            int(row["x"]),
            row["path"],
        ),
    )
    by_slide: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in ordered:
        by_slide[row["slide_id"]].append(row)

    chosen: list[dict[str, str]] = []
    for slide_id in sorted(by_slide):
        slide_rows = by_slide[slide_id]
        chosen.append(slide_rows[len(slide_rows) // 2])
        if len(chosen) == count:
            return chosen

    selected_paths = {row["path"] for row in chosen}
    for row in evenly_spaced(ordered, count * 2):
        if row["path"] not in selected_paths:
            chosen.append(row)
            selected_paths.add(row["path"])
        if len(chosen) == count:
            break
    return chosen


def make_thumbnail(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = ImageOps.fit(
            image,
            (256, 256),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        image.save(
            destination,
            format="JPEG",
            quality=80,
            optimize=True,
            progressive=True,
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs() -> None:
    required = [
        TEMPLATE_DIR / "index.html",
        TEMPLATE_DIR / "styles.css",
        TEMPLATE_DIR / "app.js",
        RESULT_DIR / "experiment_results.json",
        RESULT_DIR / "paired_model_comparison.json",
        RESULT_DIR / "run_metadata.json",
        RESULT_DIR / "REPORT.md",
        RESULT_DIR / "VALIDATION.md",
        MANIFEST_PATH,
        DATASET_SUMMARY_PATH,
        ATTENTION_PATH,
        *MODEL_FILES.values(),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing report inputs:\n" + "\n".join(missing))


def build_report(output_dir: Path) -> dict[str, Any]:
    validate_inputs()
    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = output_dir / "assets"
    data_dir = output_dir / "data"
    samples_dir = output_dir / "samples"
    documents_dir = output_dir / "documents"
    for directory in (assets_dir, data_dir, samples_dir, documents_dir):
        directory.mkdir(parents=True, exist_ok=True)

    shutil.copy2(TEMPLATE_DIR / "index.html", output_dir / "index.html")
    shutil.copy2(TEMPLATE_DIR / "styles.css", assets_dir / "styles.css")
    shutil.copy2(TEMPLATE_DIR / "app.js", assets_dir / "app.js")

    charts_dir = assets_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        RESULT_DIR
        / "mean_pool_logistic"
        / "predefined_test_diagnostics.png",
        charts_dir / "baseline-diagnostics.png",
    )
    shutil.copy2(
        RESULT_DIR
        / "gated_attention_mil"
        / "predefined_test_diagnostics.png",
        charts_dir / "mil-diagnostics.png",
    )

    document_sources = {
        "REPORT.md": RESULT_DIR / "REPORT.md",
        "VALIDATION.md": RESULT_DIR / "VALIDATION.md",
        "experiment_results.json": RESULT_DIR / "experiment_results.json",
        "paired_model_comparison.json": RESULT_DIR
        / "paired_model_comparison.json",
        "mean_pool_predictions.csv": MODEL_FILES["baseline"],
        "mil_predictions.csv": MODEL_FILES["mil"],
        "attention_top_tiles.csv": ATTENTION_PATH,
    }
    for name, source in document_sources.items():
        shutil.copy2(source, documents_dir / name)

    manifest_rows = read_csv(MANIFEST_PATH)
    manifest_by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    manifest_lookup: dict[tuple[str, str], dict[str, str]] = {}
    for row in manifest_rows:
        manifest_by_patient[row["patient_id"]].append(row)
        key = (row["patient_id"], Path(row["path"]).name)
        if key in manifest_lookup:
            raise ValueError(f"Duplicate manifest basename for patient: {key}")
        manifest_lookup[key] = row

    predictions: dict[str, dict[str, dict[str, str]]] = {}
    for model_key, path in MODEL_FILES.items():
        model_rows = read_csv(path)
        predictions[model_key] = {row["patient_id"]: row for row in model_rows}
        if len(predictions[model_key]) != len(model_rows):
            raise ValueError(f"Duplicate patient in {path}")

    if set(predictions["baseline"]) != set(predictions["mil"]):
        raise ValueError("Model prediction patient sets differ")
    if set(predictions["baseline"]) != set(manifest_by_patient):
        raise ValueError("Prediction and manifest patient sets differ")

    attention_by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_csv(ATTENTION_PATH):
        patient_id = row["patient_id"]
        basename = Path(row["tile_path"]).name
        manifest_row = manifest_lookup.get((patient_id, basename))
        if manifest_row is None:
            raise ValueError(
                f"Attention tile not found in manifest: {patient_id}/{basename}"
            )
        attention_by_patient[patient_id].append(
            {
                "rank": int(row["rank"]),
                "attention": float(row["attention"]),
                "manifest": manifest_row,
            }
        )
    for rows in attention_by_patient.values():
        rows.sort(key=lambda item: item["rank"])

    patient_records: list[dict[str, Any]] = []
    thumbnail_count = 0
    for patient_id in sorted(manifest_by_patient):
        baseline_row = predictions["baseline"][patient_id]
        mil_row = predictions["mil"][patient_id]
        if (
            baseline_row["split"] != mil_row["split"]
            or baseline_row["label"] != mil_row["label"]
        ):
            raise ValueError(f"Model metadata differs for {patient_id}")

        split = baseline_row["split"]
        label = int(baseline_row["label"])
        patient_tiles = manifest_by_patient[patient_id]
        slide_ids = sorted({row["slide_id"] for row in patient_tiles})
        baseline = parse_prediction(baseline_row)
        mil = parse_prediction(mil_row)

        selected: list[dict[str, Any]] = []
        if split == "predefined_test":
            attention_rows = attention_by_patient.get(patient_id, [])
            if not attention_rows:
                raise ValueError(f"Missing TEST attention rows for {patient_id}")
            for item in attention_rows[:6]:
                selected.append(
                    {
                        "manifest": item["manifest"],
                        "rank": item["rank"],
                        "attention": item["attention"],
                    }
                )
            preview_mode = "MIL 高注意力图块（探索性质控）"
        else:
            for row in representative_tiles(patient_tiles, count=4):
                selected.append(
                    {"manifest": row, "rank": None, "attention": None}
                )
            preview_mode = "患者内均匀抽取的代表图块"

        gallery: list[dict[str, Any]] = []
        for index, item in enumerate(selected, start=1):
            manifest_row = item["manifest"]
            source = ROOT / Path(manifest_row["path"])
            if not source.is_file():
                raise FileNotFoundError(source)
            relative_thumb = (
                Path("samples") / patient_id / f"{index:02d}.jpg"
            )
            destination = output_dir / relative_thumb
            make_thumbnail(source, destination)
            thumbnail_count += 1
            gallery.append(
                {
                    "thumb": relative_thumb.as_posix(),
                    "slideId": manifest_row["slide_id"],
                    "x": int(manifest_row["x"]),
                    "y": int(manifest_row["y"]),
                    "sourceFile": source.name,
                    "rank": item["rank"],
                    "attention": item["attention"],
                }
            )

        if baseline["prediction"] is None or mil["prediction"] is None:
            agreement = "unthresholded"
        elif baseline["prediction"] == mil["prediction"]:
            agreement = "agree"
        else:
            agreement = "disagree"

        patient_records.append(
            {
                "id": patient_id,
                "split": split,
                "splitLabel": SPLIT_LABELS[split],
                "label": label,
                "labelText": "MSI-H" if label else "non-MSI-H",
                "tileCount": len(patient_tiles),
                "slideCount": len(slide_ids),
                "slideIds": slide_ids,
                "baseline": baseline,
                "mil": mil,
                "agreement": agreement,
                "probabilityDifference": abs(
                    baseline["probability"] - mil["probability"]
                ),
                "previewMode": preview_mode,
                "gallery": gallery,
            }
        )

    experiment = read_json(RESULT_DIR / "experiment_results.json")
    dataset_summary = read_json(DATASET_SUMMARY_PATH)
    comparison = read_json(RESULT_DIR / "paired_model_comparison.json")
    run_metadata = read_json(RESULT_DIR / "run_metadata.json")
    results_by_model = {
        item["model"]: item for item in experiment["results"]
    }

    split_counts: dict[str, dict[str, int]] = {}
    for split in SPLIT_LABELS:
        rows = [patient for patient in patient_records if patient["split"] == split]
        split_counts[split] = {
            "patients": len(rows),
            "positives": sum(patient["label"] for patient in rows),
            "tiles": sum(patient["tileCount"] for patient in rows),
        }

    report_data = {
        "meta": {
            "title": "TCGA-CRC-DX 患者级 MSI-H 预测实验报告",
            "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
            "seed": experiment["seed"],
            "device": experiment["device"],
            "bootstrapRepetitions": experiment["bootstrap_repetitions"],
            "targetSensitivity": experiment["target_sensitivity"],
            "portable": True,
            "dataNote": (
                "公开图块由发布者人工圈定肿瘤区域并完成 Macenko "
                "颜色标准化；本报告为 TCGA 内部预定义 TEST 评估。"
            ),
        },
        "dataset": dataset_summary,
        "splits": split_counts,
        "models": {
            "baseline": {
                "id": "mean_pool_logistic",
                "name": MODEL_LABELS["mean_pool_logistic"],
                "shortName": "均值池化基线",
                "chart": "assets/charts/baseline-diagnostics.png",
                **results_by_model["mean_pool_logistic"],
            },
            "mil": {
                "id": "gated_attention_mil",
                "name": MODEL_LABELS["gated_attention_mil"],
                "shortName": "门控注意力 MIL",
                "chart": "assets/charts/mil-diagnostics.png",
                **results_by_model["gated_attention_mil"],
            },
        },
        "comparison": comparison,
        "environment": run_metadata["environment"],
        "patients": patient_records,
    }
    data_payload = (
        "window.REPORT_DATA = "
        + json.dumps(
            report_data,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        + ";\n"
    )
    (data_dir / "report-data.js").write_text(data_payload, encoding="utf-8")

    readme = """TCGA-CRC-DX 离线交互报告
================================

使用方法：
1. 保持本文件夹结构不变。
2. 双击 index.html。
3. 使用当前版本的 Chrome、Edge、Firefox 或 Safari 查看。

报告不需要联网、不需要安装程序，也不需要启动本地服务器。
患者预览图、诊断图、结构化结果和预测 CSV 均已复制到本文件夹内，
所有网页引用均使用相对路径。因此可以整体复制本文件夹后继续使用。

重要说明：
- 建模集显示的是 OOF 概率，未应用最终校准阈值。
- 校准集和锁定 TEST 显示 Platt 校准概率及校准集确定的阈值。
- TEST 是发布者预定义的 TCGA 内部测试集，不是本院外部临床验证。
- 图块预览和 MIL 注意力仅用于探索性质控，不能替代病理或分子检测。
"""
    (output_dir / "README.txt").write_text(readme, encoding="utf-8")

    manifest_entries: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "file-manifest.json":
            manifest_entries.append(
                {
                    "path": path.relative_to(output_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    file_manifest = {
        "generatedAt": report_data["meta"]["generatedAt"],
        "files": manifest_entries,
    }
    (output_dir / "file-manifest.json").write_text(
        json.dumps(file_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "output": str(output_dir),
        "patients": len(patient_records),
        "thumbnails": thumbnail_count,
        "files": len(manifest_entries) + 1,
        "bytes": sum(
            path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the portable offline TCGA-CRC-DX HTML report."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "tcga_crc_msi_html_report",
    )
    arguments = parser.parse_args()
    output = arguments.output
    if not output.is_absolute():
        output = ROOT / output
    result = build_report(output.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
