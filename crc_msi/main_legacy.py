from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import (
    file_md5,
    index_tiles,
    safe_extract_zip,
    write_manifest,
    write_summary,
)
from .experiment import run_experiment
from .features import extract_patient_features


ZENODO_FILES = {
    "TRAIN.zip": {
        "size": 1_279_103_781,
        "md5": "b93b040fb6057b91f0524dd71a73273e",
    },
    "TEST.zip": {
        "size": 2_084_051_578,
        "md5": "cf2f738a256da1a9353decb79663ebba",
    },
}


def command_extract(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    archives = [args.train_zip.resolve(), args.test_zip.resolve()]
    verification: dict[str, dict[str, str | int]] = {}
    for archive in archives:
        expected = ZENODO_FILES.get(archive.name)
        if expected is None:
            raise RuntimeError(f"Unexpected archive name: {archive.name}")
        actual_size = archive.stat().st_size
        if actual_size != expected["size"]:
            raise RuntimeError(
                f"{archive.name} has {actual_size} bytes; "
                f"expected {expected['size']}"
            )
        actual_md5 = file_md5(archive)
        if actual_md5.lower() != expected["md5"]:
            raise RuntimeError(
                f"{archive.name} MD5 mismatch: {actual_md5} != "
                f"{expected['md5']}"
            )
        verification[archive.name] = {
            "size": actual_size,
            "md5": actual_md5,
        }
        print(f"VERIFIED {archive.name} size={actual_size} md5={actual_md5}")
        safe_extract_zip(archive, output)
        print(f"EXTRACTED {archive.name} -> {output}")
    (output / "extraction_complete.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def command_index(args: argparse.Namespace) -> None:
    records = index_tiles(args.tiles, workspace=Path.cwd())
    write_manifest(records, args.manifest)
    write_summary(records, args.summary)
    print(args.summary.read_text(encoding="utf-8"))


def command_features(args: argparse.Namespace) -> None:
    result = extract_patient_features(
        manifest_path=args.manifest,
        output_dir=args.output,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
        max_tiles_per_patient=args.max_tiles_per_patient,
        seed=args.seed,
        pretrained=not args.random_weights,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def command_train(args: argparse.Namespace) -> None:
    result = run_experiment(
        feature_dir=args.features,
        output_dir=args.output,
        device=args.device,
        n_splits=args.folds,
        seed=args.seed,
        bootstrap_repetitions=args.bootstrap,
        target_sensitivity=args.target_sensitivity,
        mil_epochs=args.mil_epochs,
        mil_patience=args.mil_patience,
        max_instances=args.max_instances,
    )
    print(
        json.dumps(
            {
                "report": str((args.output / "REPORT.md").resolve()),
                "elapsed_seconds": result["elapsed_seconds"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _write_synthetic_bag(
    path: Path,
    *,
    patient_id: str,
    label: int,
    split: str,
    rng: np.random.Generator,
    dimension: int = 32,
    instances: int = 20,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    features = rng.normal(0, 1, size=(instances, dimension)).astype(np.float32)
    if label:
        features[:, :8] += 0.9
    slide_ids = np.asarray(
        [f"{patient_id}-SLIDE-{index // 10}" for index in range(instances)]
    )
    paths = np.asarray(
        [f"synthetic/{patient_id}_{index}.png" for index in range(instances)]
    )
    np.savez_compressed(
        path,
        features=features.astype(np.float16),
        patient_id=np.asarray(patient_id),
        label=np.asarray(label, dtype=np.int64),
        split=np.asarray(split),
        slide_ids=slide_ids,
        paths=paths,
        x=np.arange(instances, dtype=np.int64),
        y=np.zeros(instances, dtype=np.int64),
    )


def command_smoke(args: argparse.Namespace) -> None:
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(
            f"Smoke output directory is not empty: {root}. "
            "Choose a new --output path."
        )
    features = root / "features"
    rng = np.random.default_rng(2025)
    for split, count in (("train", 30), ("test", 14)):
        for index in range(count):
            label = index % 2
            patient_id = f"SYN-{split.upper()}-{index:04d}"
            _write_synthetic_bag(
                features / split / f"{patient_id}.npz",
                patient_id=patient_id,
                label=label,
                split=split,
                rng=rng,
            )
    run_experiment(
        feature_dir=features,
        output_dir=root / "results",
        device="cpu",
        n_splits=3,
        seed=2025,
        bootstrap_repetitions=100,
        target_sensitivity=0.90,
        mil_epochs=5,
        mil_patience=3,
        max_instances=16,
    )
    print(f"SMOKE_OK report={root / 'results' / 'REPORT.md'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m crc_msi",
        description="Patient-level TCGA colorectal MSI experiment",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract")
    extract.add_argument(
        "--train-zip", type=Path, default=Path("data/raw/TRAIN.zip")
    )
    extract.add_argument(
        "--test-zip", type=Path, default=Path("data/raw/TEST.zip")
    )
    extract.add_argument(
        "--output", type=Path, default=Path("data/tiles")
    )
    extract.set_defaults(func=command_extract)

    index = subparsers.add_parser("index")
    index.add_argument("--tiles", type=Path, default=Path("data/tiles"))
    index.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/tiles.csv"),
    )
    index.add_argument(
        "--summary",
        type=Path,
        default=Path("data/manifests/dataset_summary.json"),
    )
    index.set_defaults(func=command_index)

    features = subparsers.add_parser("features")
    features.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/tiles.csv"),
    )
    features.add_argument(
        "--output",
        type=Path,
        default=Path("data/features/inception_v3"),
    )
    features.add_argument("--device", default="cuda")
    features.add_argument("--batch-size", type=int, default=48)
    features.add_argument("--workers", type=int, default=4)
    features.add_argument("--max-tiles-per-patient", type=int)
    features.add_argument("--seed", type=int, default=2025)
    features.add_argument("--random-weights", action="store_true")
    features.add_argument("--overwrite", action="store_true")
    features.set_defaults(func=command_features)

    train = subparsers.add_parser("train")
    train.add_argument(
        "--features",
        type=Path,
        default=Path("data/features/inception_v3"),
    )
    train.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/tcga_crc_msi"),
    )
    train.add_argument("--device", default="cuda")
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--seed", type=int, default=2025)
    train.add_argument("--bootstrap", type=int, default=2000)
    train.add_argument("--target-sensitivity", type=float, default=0.90)
    train.add_argument("--mil-epochs", type=int, default=50)
    train.add_argument("--mil-patience", type=int, default=8)
    train.add_argument("--max-instances", type=int, default=512)
    train.set_defaults(func=command_train)

    smoke = subparsers.add_parser("smoke")
    smoke.add_argument(
        "--output", type=Path, default=Path("artifacts/smoke")
    )
    smoke.set_defaults(func=command_smoke)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
