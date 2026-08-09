from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
PATIENT_PATTERN = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)
COORDINATE_PATTERN = re.compile(r"_\((\d+),(\d+)\)")

POSITIVE_LABELS = {
    "msih",
    "msi-h",
    "msi_high",
    "msi-high",
    "dmmr",
}
NEGATIVE_LABELS = {
    "nonmsih",
    "non-msih",
    "non_msi_h",
    "mss",
    "msil",
    "msi-l",
    "pmmr",
}


@dataclass(frozen=True)
class TileRecord:
    path: str
    split: str
    label: int
    label_name: str
    patient_id: str
    slide_id: str
    x: int | None
    y: int | None


def _normalise_component(value: str) -> str:
    return value.strip().lower().replace(" ", "")


def infer_split(path: Path) -> str:
    components = {_normalise_component(part) for part in path.parts}
    train_matches = components.intersection({"train", "training"})
    test_matches = components.intersection({"test", "testing"})
    if train_matches and not test_matches:
        return "train"
    if test_matches and not train_matches:
        return "test"
    raise ValueError(f"Cannot infer a unique TRAIN/TEST split from {path}")


def infer_label(path: Path) -> tuple[int, str]:
    components = {_normalise_component(part) for part in path.parts}
    positive = components.intersection(POSITIVE_LABELS)
    negative = components.intersection(NEGATIVE_LABELS)
    if positive and not negative:
        return 1, sorted(positive)[0]
    if negative and not positive:
        return 0, sorted(negative)[0]
    raise ValueError(f"Cannot infer a unique MSI label from {path}")


def parse_patient_id(filename: str) -> str:
    match = PATIENT_PATTERN.search(filename)
    if match is None:
        raise ValueError(f"No TCGA patient barcode found in {filename}")
    return match.group(1).upper()


def parse_slide_id(filename: str) -> str:
    stem = Path(filename).stem
    coordinate_match = COORDINATE_PATTERN.search(stem)
    if coordinate_match:
        stem = stem[: coordinate_match.start()]
    return stem.split(".", maxsplit=1)[0].upper()


def parse_coordinates(filename: str) -> tuple[int | None, int | None]:
    match = COORDINATE_PATTERN.search(Path(filename).stem)
    if match is None:
        return None, None
    return int(match.group(1)), int(match.group(2))


def safe_extract_zip(archive: Path, destination: Path) -> None:
    """Extract a ZIP while rejecting path traversal and partial archives."""
    archive = archive.resolve()
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        bad_member = handle.testzip()
        if bad_member is not None:
            raise RuntimeError(f"CRC failure in {archive.name}: {bad_member}")
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise RuntimeError(
                    f"Unsafe path {member.filename!r} in {archive.name}"
                )
        handle.extractall(destination)


def index_tiles(root: Path, workspace: Path | None = None) -> list[TileRecord]:
    root = root.resolve()
    workspace = workspace.resolve() if workspace else Path.cwd().resolve()
    records: list[TileRecord] = []
    errors: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            split = infer_split(path.relative_to(root))
            label, label_name = infer_label(path.relative_to(root))
            patient_id = parse_patient_id(path.name)
            slide_id = parse_slide_id(path.name)
            x, y = parse_coordinates(path.name)
            try:
                stored_path = path.relative_to(workspace).as_posix()
            except ValueError:
                stored_path = path.as_posix()
            records.append(
                TileRecord(
                    path=stored_path,
                    split=split,
                    label=label,
                    label_name=label_name,
                    patient_id=patient_id,
                    slide_id=slide_id,
                    x=x,
                    y=y,
                )
            )
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        preview = "\n".join(errors[:10])
        raise RuntimeError(
            f"Failed to index {len(errors)} image(s). First errors:\n{preview}"
        )
    if not records:
        raise RuntimeError(f"No supported image files found below {root}")
    validate_records(records)
    return records


def validate_records(records: Sequence[TileRecord]) -> None:
    labels_by_patient: dict[str, set[int]] = defaultdict(set)
    splits_by_patient: dict[str, set[str]] = defaultdict(set)
    labels_by_slide: dict[str, set[int]] = defaultdict(set)
    splits_by_slide: dict[str, set[str]] = defaultdict(set)
    paths: set[str] = set()
    duplicates: list[str] = []

    for record in records:
        labels_by_patient[record.patient_id].add(record.label)
        splits_by_patient[record.patient_id].add(record.split)
        labels_by_slide[record.slide_id].add(record.label)
        splits_by_slide[record.slide_id].add(record.split)
        if record.path in paths:
            duplicates.append(record.path)
        paths.add(record.path)

    conflicts = {
        patient: values
        for patient, values in labels_by_patient.items()
        if len(values) != 1
    }
    leakage = {
        patient: values
        for patient, values in splits_by_patient.items()
        if len(values) != 1
    }
    slide_conflicts = {
        slide: values for slide, values in labels_by_slide.items() if len(values) != 1
    }
    slide_leakage = {
        slide: values for slide, values in splits_by_slide.items() if len(values) != 1
    }
    if conflicts or leakage or slide_conflicts or slide_leakage or duplicates:
        raise RuntimeError(
            "Manifest integrity failure: "
            f"patient_label_conflicts={len(conflicts)}, "
            f"patient_split_leakage={len(leakage)}, "
            f"slide_label_conflicts={len(slide_conflicts)}, "
            f"slide_split_leakage={len(slide_leakage)}, "
            f"duplicate_paths={len(duplicates)}"
        )


def write_manifest(records: Sequence[TileRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(records[0]).keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def read_manifest(path: Path) -> list[TileRecord]:
    records: list[TileRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            records.append(
                TileRecord(
                    path=row["path"],
                    split=row["split"],
                    label=int(row["label"]),
                    label_name=row["label_name"],
                    patient_id=row["patient_id"],
                    slide_id=row["slide_id"],
                    x=int(row["x"]) if row["x"] else None,
                    y=int(row["y"]) if row["y"] else None,
                )
            )
    validate_records(records)
    return records


def manifest_summary(records: Sequence[TileRecord]) -> dict:
    patients: dict[str, TileRecord] = {}
    slides: dict[str, TileRecord] = {}
    tiles_by_patient: Counter[str] = Counter()
    for record in records:
        patients.setdefault(record.patient_id, record)
        slides.setdefault(record.slide_id, record)
        tiles_by_patient[record.patient_id] += 1

    by_split: dict[str, dict[str, int | dict[str, int]]] = {}
    for split in sorted({record.split for record in records}):
        split_tiles = [record for record in records if record.split == split]
        split_patients = {
            record.patient_id: record for record in split_tiles
        }
        split_slides = {record.slide_id: record for record in split_tiles}
        patient_labels = Counter(
            record.label for record in split_patients.values()
        )
        by_split[split] = {
            "tiles": len(split_tiles),
            "slides": len(split_slides),
            "patients": len(split_patients),
            "patients_msih": patient_labels[1],
            "patients_non_msih": patient_labels[0],
        }

    tile_counts = sorted(tiles_by_patient.values())
    return {
        "tiles": len(records),
        "slides": len(slides),
        "patients": len(patients),
        "splits": by_split,
        "tiles_per_patient": {
            "min": tile_counts[0],
            "median": tile_counts[len(tile_counts) // 2],
            "max": tile_counts[-1],
        },
    }


def write_summary(records: Sequence[TileRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest_summary(records), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def group_by_patient(
    records: Iterable[TileRecord],
) -> dict[str, list[TileRecord]]:
    grouped: dict[str, list[TileRecord]] = defaultdict(list)
    for record in records:
        grouped[record.patient_id].append(record)
    return {
        patient: sorted(rows, key=lambda item: item.path)
        for patient, rows in sorted(grouped.items())
    }


def stratified_patient_folds(
    patient_labels: dict[str, int],
    n_splits: int,
    seed: int,
) -> list[tuple[list[str], list[str]]]:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    by_label: dict[int, list[str]] = defaultdict(list)
    for patient, label in sorted(patient_labels.items()):
        by_label[label].append(patient)
    if set(by_label) != {0, 1}:
        raise ValueError("Both MSI-H and non-MSI-H patients are required")
    if min(len(values) for values in by_label.values()) < n_splits:
        raise ValueError(
            "The minority class has fewer patients than requested folds"
        )

    rng = random.Random(seed)
    validation_folds: list[list[str]] = [[] for _ in range(n_splits)]
    for label in (0, 1):
        patients = by_label[label][:]
        rng.shuffle(patients)
        for index, patient in enumerate(patients):
            validation_folds[index % n_splits].append(patient)

    all_patients = set(patient_labels)
    folds: list[tuple[list[str], list[str]]] = []
    for validation in validation_folds:
        validation_set = set(validation)
        training = sorted(all_patients - validation_set)
        folds.append((training, sorted(validation_set)))
    return folds


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
