from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

from lxml import html
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "artifacts" / "tcga_crc_msi_optimized_html_report"
DATA_PREFIX = "window.REPORT_DATA = "
EXPECTED_SPLITS = {
    "modeling_oof": 225,
    "calibration_holdout": 56,
    "predefined_test": 142,
}
EXPECTED_CONFUSIONS = {
    "baseline": {"TP": 18, "FP": 46, "TN": 75, "FN": 3},
    "mil": {"TP": 15, "FP": 34, "TN": 87, "FN": 6},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_report_data(report_dir: Path) -> dict:
    path = report_dir / "data" / "report-data.js"
    payload = path.read_text(encoding="utf-8")
    if not payload.startswith(DATA_PREFIX) or not payload.rstrip().endswith(";"):
        raise AssertionError("report-data.js wrapper is invalid")
    return json.loads(payload[len(DATA_PREFIX) :].strip()[:-1])


def validate_html_resources(report_dir: Path) -> int:
    index_path = report_dir / "index.html"
    document = html.fromstring(index_path.read_text(encoding="utf-8"))
    resources: set[str] = set()
    for attribute in ("src", "href"):
        for node in document.xpath(f"//*[@{attribute}]"):
            value = node.get(attribute, "").strip()
            if not value or value.startswith("#"):
                continue
            parsed = urlparse(value)
            if parsed.scheme or parsed.netloc:
                raise AssertionError(f"Non-relative resource in HTML: {value}")
            relative = Path(unquote(parsed.path))
            if relative.is_absolute() or ".." in relative.parts:
                raise AssertionError(f"Unsafe HTML resource path: {value}")
            if not (report_dir / relative).is_file():
                raise AssertionError(f"Missing HTML resource: {value}")
            resources.add(relative.as_posix())
    return len(resources)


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
        "相对旧版 MIL",
        "不能据此宣称优化 MIL 优于优化基线",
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


def validate_portability(report_dir: Path) -> int:
    runtime_files = [
        report_dir / "index.html",
        report_dir / "assets" / "styles.css",
        report_dir / "assets" / "app.js",
        report_dir / "data" / "report-data.js",
    ]
    runtime_forbidden = [
        re.compile(r"[A-Za-z]:(?:[/\\]|\\\\)"),
        re.compile(r"file://", re.IGNORECASE),
        re.compile(r"https?://", re.IGNORECASE),
        re.compile(r"\bfetch\s*\(", re.IGNORECASE),
        re.compile(r"\bXMLHttpRequest\b"),
        re.compile(r'type\s*=\s*["\']module["\']', re.IGNORECASE),
    ]
    for path in runtime_files:
        content = path.read_text(encoding="utf-8")
        for pattern in runtime_forbidden:
            if pattern.search(content):
                raise AssertionError(
                    f"Non-portable runtime pattern {pattern.pattern!r} in {path}"
                )

    text_extensions = {".html", ".css", ".js", ".json", ".csv", ".md", ".txt"}
    scanned = 0
    absolute_path = re.compile(r"[A-Za-z]:(?:[/\\]|\\\\)")
    for path in report_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_extensions:
            continue
        scanned += 1
        content = path.read_text(encoding="utf-8")
        if absolute_path.search(content):
            raise AssertionError(f"Host absolute path remains in {path}")
    return scanned


def confusion(rows: list[dict], model_key: str) -> dict[str, int]:
    counts = Counter(row[model_key]["outcome"] for row in rows)
    return {name: counts[name] for name in ("TP", "FP", "TN", "FN")}


def validate_model_metrics(data: dict, documents: dict) -> None:
    document_results = {
        result["model"]: result for result in documents["results"]
    }
    mapping = {
        "baseline": "mean_pool_logistic",
        "mil": "gated_attention_mil",
    }
    for report_key, model_id in mapping.items():
        report_model = data["models"][report_key]
        document_model = document_results[model_id]
        if report_model["predefined_test_metrics"] != document_model[
            "predefined_test_metrics"
        ]:
            raise AssertionError(f"{report_key} TEST metrics differ from document")
        if report_model["optimization_config"] != document_model[
            "optimization_config"
        ]:
            raise AssertionError(f"{report_key} optimization config differs")
    if data["optimization"]["selectedHyperparameters"] != documents[
        "selected_hyperparameters"
    ]:
        raise AssertionError("Selected hyperparameters differ from document")


def validate_data(report_dir: Path, data: dict) -> dict:
    patients = data["patients"]
    if len(patients) != 423:
        raise AssertionError(f"Expected 423 patients, found {len(patients)}")
    ids = [patient["id"] for patient in patients]
    if len(ids) != len(set(ids)):
        raise AssertionError("Duplicate patient IDs")
    if dict(Counter(patient["split"] for patient in patients)) != EXPECTED_SPLITS:
        raise AssertionError("Patient split counts differ")
    if (
        data["dataset"]["patients"] != 423
        or data["dataset"]["slides"] != 428
        or data["dataset"]["tiles"] != 51918
    ):
        raise AssertionError("Dataset totals differ")

    gallery_paths: set[str] = set()
    thumbnail_count = 0
    for patient in patients:
        if patient["label"] not in (0, 1):
            raise AssertionError(f"Invalid label: {patient['id']}")
        if patient["slideCount"] != len(patient["slideIds"]):
            raise AssertionError(f"Slide count differs: {patient['id']}")
        if not patient["gallery"]:
            raise AssertionError(f"Missing gallery: {patient['id']}")
        for model_key in ("baseline", "mil"):
            model = patient[model_key]
            probability = model["probability"]
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise AssertionError(
                    f"Invalid probability: {patient['id']}/{model_key}"
                )
            if patient["split"] == "modeling_oof":
                if (
                    model["probabilityRole"] != "uncalibrated_sigmoid"
                    or model["threshold"] is not None
                    or model["prediction"] is not None
                    or model["outcome"] != "unthresholded"
                ):
                    raise AssertionError(
                        f"OOF semantics differ: {patient['id']}/{model_key}"
                    )
            elif (
                model["probabilityRole"] != "platt_calibrated"
                or model["threshold"] is None
                or model["prediction"] not in (0, 1)
                or model["prediction"]
                != int(probability >= model["threshold"])
            ):
                raise AssertionError(
                    f"Calibrated semantics differ: {patient['id']}/{model_key}"
                )
        for item in patient["gallery"]:
            relative = Path(item["thumb"])
            if relative.is_absolute() or ".." in relative.parts:
                raise AssertionError(f"Unsafe gallery path: {item['thumb']}")
            if item["thumb"] in gallery_paths:
                raise AssertionError(f"Duplicate gallery path: {item['thumb']}")
            gallery_paths.add(item["thumb"])
            image_path = report_dir / relative
            if not image_path.is_file():
                raise AssertionError(f"Missing gallery image: {item['thumb']}")
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                if image.size != (256, 256) or image.format != "JPEG":
                    raise AssertionError(
                        f"Unexpected thumbnail: {item['thumb']}"
                    )
            thumbnail_count += 1

    test_rows = [
        patient
        for patient in patients
        if patient["split"] == "predefined_test"
    ]
    if len(test_rows) != 142 or sum(row["label"] for row in test_rows) != 21:
        raise AssertionError("TEST composition differs")
    for model_key, expected in EXPECTED_CONFUSIONS.items():
        actual = confusion(test_rows, model_key)
        if actual != expected:
            raise AssertionError(
                f"{model_key} confusion differs: {actual} != {expected}"
            )
        metrics = data["models"][model_key]["predefined_test_metrics"]
        if any(metrics[name.lower()] != value for name, value in actual.items()):
            raise AssertionError(f"{model_key} embedded confusion differs")

    documents = json.loads(
        (report_dir / "documents" / "experiment_results.json").read_text(
            encoding="utf-8"
        )
    )
    validate_model_metrics(data, documents)
    comparison = json.loads(
        (report_dir / "documents" / "optimization_comparison.json").read_text(
            encoding="utf-8"
        )
    )
    if comparison != data["optimizationComparison"]:
        raise AssertionError("Optimization comparison differs")
    search = json.loads(
        (report_dir / "documents" / "hyperparameter_search.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        search["protocol"]["test_loaded_during_search"] is not False
        or search["protocol"]["candidate_selection_data"]
        != "modeling patients only"
        or search["protocol"]["calibration_used_for_candidate_selection"]
        is not False
    ):
        raise AssertionError("Search isolation metadata differs")
    return {
        "patients": len(patients),
        "testPatients": len(test_rows),
        "thumbnails": thumbnail_count,
        "testAgreement": dict(
            Counter(patient["agreement"] for patient in test_rows)
        ),
        "confusions": {
            key: confusion(test_rows, key) for key in ("baseline", "mil")
        },
    }


def validate_file_manifest(report_dir: Path) -> int:
    path = report_dir / "file-manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    listed = payload["files"]
    listed_paths = {entry["path"] for entry in listed}
    actual_paths = {
        file.relative_to(report_dir).as_posix()
        for file in report_dir.rglob("*")
        if file.is_file() and file.name != "file-manifest.json"
    }
    if len(listed_paths) != len(listed):
        raise AssertionError("Duplicate file-manifest entries")
    if listed_paths != actual_paths:
        raise AssertionError(
            "File-manifest membership differs: "
            f"missing={sorted(actual_paths - listed_paths)}, "
            f"extra={sorted(listed_paths - actual_paths)}"
        )
    for entry in listed:
        file = report_dir / Path(entry["path"])
        if file.stat().st_size != entry["bytes"]:
            raise AssertionError(f"Size differs: {entry['path']}")
        if sha256(file) != entry["sha256"]:
            raise AssertionError(f"SHA256 differs: {entry['path']}")
    return len(listed) + 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the optimized portable TCGA-CRC-DX HTML report."
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    arguments = parser.parse_args()
    report_dir = arguments.report
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir
    report_dir = report_dir.resolve()
    if not report_dir.is_dir():
        raise FileNotFoundError(report_dir)

    resource_count = validate_html_resources(report_dir)
    data = load_report_data(report_dir)
    validate_frontend(report_dir, data)
    scanned_text_files = validate_portability(report_dir)
    summary = validate_data(report_dir, data)
    file_count = validate_file_manifest(report_dir)
    summary.update(
        {
            "htmlResources": resource_count,
            "textFilesScanned": scanned_text_files,
            "files": file_count,
            "bytes": sum(
                path.stat().st_size
                for path in report_dir.rglob("*")
                if path.is_file()
            ),
            "status": "PASS",
        }
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
