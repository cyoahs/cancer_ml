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
DEFAULT_REPORT = ROOT / "artifacts" / "tcga_crc_msi_html_report"
DATA_PREFIX = "window.REPORT_DATA = "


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
    raw = payload[len(DATA_PREFIX) :].strip()
    return json.loads(raw[:-1])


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
            target = report_dir / relative
            if not target.is_file():
                raise AssertionError(f"Missing HTML resource: {value}")
            resources.add(relative.as_posix())
    return len(resources)


def validate_portable_sources(report_dir: Path) -> None:
    source_files = [
        report_dir / "index.html",
        report_dir / "assets" / "styles.css",
        report_dir / "assets" / "app.js",
        report_dir / "data" / "report-data.js",
    ]
    forbidden = [
        re.compile(r"[A-Za-z]:[/\\]"),
        re.compile(r"file://", re.IGNORECASE),
        re.compile(r"https?://", re.IGNORECASE),
        re.compile(r"\bfetch\s*\(", re.IGNORECASE),
        re.compile(r"\bXMLHttpRequest\b"),
        re.compile(r'type\s*=\s*["\']module["\']', re.IGNORECASE),
    ]
    for path in source_files:
        content = path.read_text(encoding="utf-8")
        for pattern in forbidden:
            if pattern.search(content):
                raise AssertionError(
                    f"Non-portable pattern {pattern.pattern!r} in {path}"
                )


def confusion(rows: list[dict], model_key: str) -> dict[str, int]:
    result = Counter()
    for patient in rows:
        result[patient[model_key]["outcome"]] += 1
    return {name: result[name] for name in ("TP", "FP", "TN", "FN")}


def validate_data(report_dir: Path, data: dict) -> dict:
    patients = data["patients"]
    if len(patients) != 423:
        raise AssertionError(f"Expected 423 patients, found {len(patients)}")
    ids = [patient["id"] for patient in patients]
    if len(set(ids)) != len(ids):
        raise AssertionError("Duplicate patient IDs in report data")

    split_counts = Counter(patient["split"] for patient in patients)
    expected_splits = {
        "modeling_oof": 225,
        "calibration_holdout": 56,
        "predefined_test": 142,
    }
    if dict(split_counts) != expected_splits:
        raise AssertionError(
            f"Split counts differ: {dict(split_counts)} != {expected_splits}"
        )

    if data["dataset"] != {
        "tiles": 51918,
        "slides": 428,
        "patients": 423,
        "splits": {
            "test": {
                "tiles": 32361,
                "slides": 144,
                "patients": 142,
                "patients_msih": 21,
                "patients_non_msih": 121,
            },
            "train": {
                "tiles": 19557,
                "slides": 284,
                "patients": 281,
                "patients_msih": 42,
                "patients_non_msih": 239,
            },
        },
        "tiles_per_patient": {"min": 1, "median": 49, "max": 500},
    }:
        raise AssertionError("Dataset summary differs from expected values")

    total_tiles = sum(patient["tileCount"] for patient in patients)
    slide_ids = {
        slide_id
        for patient in patients
        for slide_id in patient["slideIds"]
    }
    if total_tiles != 51918 or len(slide_ids) != 428:
        raise AssertionError("Patient aggregate tile/slide totals are wrong")

    gallery_paths: set[str] = set()
    thumbnail_count = 0
    for patient in patients:
        if patient["label"] not in (0, 1):
            raise AssertionError(f"Invalid label for {patient['id']}")
        if not patient["gallery"]:
            raise AssertionError(f"No preview for {patient['id']}")
        if patient["slideCount"] != len(patient["slideIds"]):
            raise AssertionError(f"Slide count mismatch for {patient['id']}")
        for model_key in ("baseline", "mil"):
            model = patient[model_key]
            probability = model["probability"]
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise AssertionError(
                    f"Invalid probability for {patient['id']}/{model_key}"
                )
            if patient["split"] == "modeling_oof":
                if (
                    model["probabilityRole"] != "uncalibrated_sigmoid"
                    or model["threshold"] is not None
                    or model["prediction"] is not None
                    or model["outcome"] != "unthresholded"
                ):
                    raise AssertionError(
                        f"OOF probability semantics wrong for {patient['id']}"
                    )
            else:
                if (
                    model["probabilityRole"] != "platt_calibrated"
                    or model["threshold"] is None
                    or model["prediction"] not in (0, 1)
                    or model["prediction"]
                    != int(probability >= model["threshold"])
                ):
                    raise AssertionError(
                        f"Calibrated prediction semantics wrong for {patient['id']}"
                    )
        for item in patient["gallery"]:
            path_text = item["thumb"]
            if re.search(r"[A-Za-z]:[/\\]", path_text):
                raise AssertionError(f"Absolute preview path: {path_text}")
            relative = Path(path_text)
            if relative.is_absolute() or ".." in relative.parts:
                raise AssertionError(f"Unsafe preview path: {path_text}")
            image_path = report_dir / relative
            if not image_path.is_file():
                raise AssertionError(f"Missing preview image: {path_text}")
            if path_text in gallery_paths:
                raise AssertionError(f"Duplicate preview path: {path_text}")
            gallery_paths.add(path_text)
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                if image.size != (256, 256) or image.format != "JPEG":
                    raise AssertionError(
                        f"Unexpected thumbnail geometry: {path_text}"
                    )
            thumbnail_count += 1

    test_rows = [
        patient
        for patient in patients
        if patient["split"] == "predefined_test"
    ]
    if sum(patient["label"] for patient in test_rows) != 21:
        raise AssertionError("TEST positive count is wrong")
    expected_confusions = {
        "baseline": {"TP": 18, "FP": 40, "TN": 81, "FN": 3},
        "mil": {"TP": 19, "FP": 76, "TN": 45, "FN": 2},
    }
    for model_key, expected in expected_confusions.items():
        actual = confusion(test_rows, model_key)
        if actual != expected:
            raise AssertionError(
                f"{model_key} confusion differs: {actual} != {expected}"
            )
        metrics = data["models"][model_key]["predefined_test_metrics"]
        if any(metrics[key.lower()] != value for key, value in actual.items()):
            raise AssertionError(f"{model_key} JSON confusion values differ")

    agreements = Counter(patient["agreement"] for patient in test_rows)
    if agreements != {"agree": 101, "disagree": 41}:
        raise AssertionError(f"Unexpected TEST agreement counts: {agreements}")

    known = next(
        patient for patient in patients if patient["id"] == "TCGA-A6-2671"
    )
    if (
        known["label"] != 0
        or abs(known["baseline"]["probability"] - 0.2992320144) > 1e-10
        or known["baseline"]["prediction"] != 1
        or abs(known["mil"]["probability"] - 0.1377403729) > 1e-10
        or known["mil"]["prediction"] != 1
    ):
        raise AssertionError("Known patient TCGA-A6-2671 differs")

    expected_metrics = {
        "baseline": {
            "auroc": 0.8307752853207399,
            "auprc": 0.46643028243219153,
            "brier": 0.10287743747778283,
            "sensitivity": 0.8571428571428571,
            "specificity": 0.6694214876033058,
            "accuracy": 0.6971830985915493,
        },
        "mil": {
            "auroc": 0.8028335301062574,
            "auprc": 0.5442308244941424,
            "brier": 0.10351267222985332,
            "sensitivity": 0.9047619047619048,
            "specificity": 0.371900826446281,
            "accuracy": 0.4507042253521127,
        },
    }
    for model_key, expected in expected_metrics.items():
        actual = data["models"][model_key]["predefined_test_metrics"]
        for key, value in expected.items():
            if abs(actual[key] - value) > 1e-12:
                raise AssertionError(
                    f"{model_key}/{key} differs: {actual[key]} != {value}"
                )

    paired = data["comparison"]
    if (
        abs(paired["auroc"]["value"] + 0.0279417552144825) > 1e-12
        or abs(paired["auprc"]["value"] - 0.07780054206195086) > 1e-12
    ):
        raise AssertionError("Paired model comparison differs")

    return {
        "patients": len(patients),
        "testPatients": len(test_rows),
        "thumbnails": thumbnail_count,
        "testAgreement": dict(agreements),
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
    if listed_paths != actual_paths:
        missing = sorted(actual_paths - listed_paths)
        extra = sorted(listed_paths - actual_paths)
        raise AssertionError(
            f"File manifest membership differs; missing={missing}, extra={extra}"
        )
    for entry in listed:
        file = report_dir / Path(entry["path"])
        if file.stat().st_size != entry["bytes"]:
            raise AssertionError(f"Size differs for {entry['path']}")
        if sha256(file) != entry["sha256"]:
            raise AssertionError(f"SHA256 differs for {entry['path']}")
    return len(listed) + 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the portable offline TCGA-CRC-DX HTML report."
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
    )
    arguments = parser.parse_args()
    report_dir = arguments.report
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir
    report_dir = report_dir.resolve()
    if not report_dir.is_dir():
        raise FileNotFoundError(report_dir)

    resource_count = validate_html_resources(report_dir)
    validate_portable_sources(report_dir)
    data = load_report_data(report_dir)
    summary = validate_data(report_dir, data)
    file_count = validate_file_manifest(report_dir)
    summary.update(
        {
            "htmlResources": resource_count,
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
