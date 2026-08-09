from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import __version__ as torchvision_version
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

from .data import TileRecord, group_by_patient, read_manifest


FEATURE_ARCHIVE_SCHEMA_VERSION = 1
FEATURE_DIMENSION = 2048
RUN_STATE_FILENAME = "feature_run_state.json"


class TileDataset(Dataset):
    def __init__(self, records: list[TileRecord], transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


def _file_hash(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _stable_patient_sample(
    rows: list[TileRecord], maximum: int | None, seed: int
) -> list[TileRecord]:
    if maximum is None or maximum <= 0 or len(rows) <= maximum:
        return rows
    stable = int(hashlib.sha1(rows[0].patient_id.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed + stable)
    selected = rng.sample(range(len(rows)), maximum)
    return [rows[index] for index in sorted(selected)]


def _resolve_record_paths(
    records: list[TileRecord], manifest_path: Path
) -> list[TileRecord]:
    """Resolve legacy relative manifest paths without relying on current CWD."""
    manifest_path = manifest_path.resolve()
    search_roots = [Path.cwd().resolve()]
    search_roots.extend(manifest_path.parent.parents)
    search_roots.insert(0, manifest_path.parent)
    resolved: list[TileRecord] = []
    missing: list[str] = []
    for record in records:
        stored = Path(record.path)
        if stored.is_absolute() and stored.exists():
            selected = stored.resolve()
        else:
            candidates = []
            for root in search_roots:
                candidate = (root / stored).resolve()
                if candidate.exists() and candidate not in candidates:
                    candidates.append(candidate)
            if len(candidates) == 1:
                selected = candidates[0]
            elif len(candidates) > 1:
                raise RuntimeError(
                    f"Ambiguous relative tile path {record.path}: {candidates}"
                )
            else:
                missing.append(record.path)
                continue
        resolved.append(replace(record, path=selected.as_posix()))
    if missing:
        raise FileNotFoundError(
            f"Could not resolve {len(missing)} tile paths; examples: "
            + ", ".join(missing[:5])
        )
    return resolved


def create_inception_encoder(
    pretrained: bool = True,
) -> tuple[nn.Module, transforms.Compose, dict]:
    weights = (
        Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
    )
    model = inception_v3(weights=weights, aux_logits=True)
    model.fc = nn.Identity()
    model.eval()

    # The full square pathology tile is retained and directly resized. This is
    # intentionally different from torchvision's ImageNet evaluation preset
    # (resize 342 + center crop 299) and is recorded in the run metadata.
    transform = transforms.Compose(
        [
            transforms.Resize((299, 299), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )

    metadata: dict[str, object] = {
        "encoder": "torchvision_inception_v3",
        "feature_dimension": 2048,
        "feature_dtype": "float16",
        "pretrained": pretrained,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision_version,
        "python_version": platform.python_version(),
        "preprocessing": "direct_resize_299_full_fov",
        "resize": [299, 299],
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
    }
    if weights is not None:
        metadata["weights"] = str(weights)
        metadata["weights_url"] = weights.url
        checkpoint_name = Path(urlparse(weights.url).path).name
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / checkpoint_name
        if not checkpoint.exists():
            raise RuntimeError(
                f"torchvision did not cache expected checkpoint {checkpoint}"
            )
        metadata["weights_sha256"] = _file_hash(checkpoint)
        metadata["weights_path"] = str(checkpoint)
    return model, transform, metadata


def _fingerprint(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_existing_feature_file(
    target: Path,
    *,
    rows: list[TileRecord],
    expected_dimension: int,
    expected_fingerprint: str | None = None,
) -> int:
    required = {
        "features",
        "patient_id",
        "label",
        "split",
        "slide_ids",
        "paths",
        "x",
        "y",
    }
    if expected_fingerprint is not None:
        required.update({"feature_schema_version", "config_fingerprint"})
    try:
        with np.load(target, allow_pickle=False) as data:
            missing = required.difference(data.files)
            if missing:
                raise RuntimeError(
                    f"{target} is missing keys: {sorted(missing)}"
                )
            if expected_fingerprint is not None:
                if int(data["feature_schema_version"].item()) != (
                    FEATURE_ARCHIVE_SCHEMA_VERSION
                ):
                    raise RuntimeError(f"{target} has an incompatible schema")
                if (
                    str(data["config_fingerprint"].item())
                    != expected_fingerprint
                ):
                    raise RuntimeError(
                        f"{target} has a different configuration fingerprint"
                    )
            features = data["features"]
            if features.shape != (len(rows), expected_dimension):
                raise RuntimeError(
                    f"{target} has features {features.shape}; expected "
                    f"{(len(rows), expected_dimension)}"
                )
            if features.dtype != np.float16:
                raise RuntimeError(
                    f"{target} has dtype {features.dtype}; expected float16"
                )
            if not np.isfinite(features).all():
                raise RuntimeError(f"{target} contains non-finite features")
            if str(data["patient_id"].item()) != rows[0].patient_id:
                raise RuntimeError(f"{target} has the wrong patient_id")
            if int(data["label"].item()) != rows[0].label:
                raise RuntimeError(f"{target} has the wrong label")
            if str(data["split"].item()) != rows[0].split:
                raise RuntimeError(f"{target} has the wrong split")
            expected_paths = np.asarray([row.path for row in rows])
            expected_slides = np.asarray([row.slide_id for row in rows])
            expected_x = np.asarray(
                [row.x if row.x is not None else -1 for row in rows],
                dtype=np.int64,
            )
            expected_y = np.asarray(
                [row.y if row.y is not None else -1 for row in rows],
                dtype=np.int64,
            )
            comparisons = (
                ("tile paths", data["paths"], expected_paths),
                ("slide IDs", data["slide_ids"], expected_slides),
                ("x coordinates", data["x"], expected_x),
                ("y coordinates", data["y"], expected_y),
            )
            for name, actual, expected in comparisons:
                if not np.array_equal(actual, expected):
                    raise RuntimeError(
                        f"{target} {name} do not match the manifest"
                    )
    except RuntimeError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"Cannot validate feature archive {target}: {exc}"
        ) from exc
    return len(rows)


def extract_patient_features(
    *,
    manifest_path: Path,
    output_dir: Path,
    device: str = "cuda",
    batch_size: int = 48,
    workers: int = 4,
    max_tiles_per_patient: int | None = None,
    seed: int = 20260725,
    pretrained: bool = True,
    overwrite: bool = False,
) -> dict:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    manifest_path = manifest_path.resolve()
    records = _resolve_record_paths(
        read_manifest(manifest_path), manifest_path
    )
    patients = group_by_patient(records)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model, transform, encoder_metadata = create_inception_encoder(
        pretrained=pretrained
    )
    model = model.to(device)
    use_amp = device.startswith("cuda")

    configuration = {
        "manifest": str(manifest_path),
        "manifest_sha256": _file_hash(manifest_path),
        "encoder": encoder_metadata,
        "device": device,
        "amp_float16": use_amp,
        "batch_size": batch_size,
        "loader_workers": workers,
        "max_tiles_per_patient": max_tiles_per_patient,
        "seed": seed,
        "deterministic_algorithms": True,
    }
    configuration["fingerprint"] = _fingerprint(configuration)
    metadata_path = output_dir / "encoder_metadata.json"
    run_state_path = output_dir / RUN_STATE_FILENAME
    for existing_path in (run_state_path, metadata_path):
        if not existing_path.exists():
            continue
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        stored_fingerprint = existing.get("fingerprint")
        if stored_fingerprint is None:
            if not overwrite:
                raise RuntimeError(
                    f"{existing_path} predates strict feature fingerprints. "
                    "Use --overwrite to rebuild this configuration or use a "
                    "new output directory."
                )
            continue
        if stored_fingerprint != configuration["fingerprint"]:
            raise RuntimeError(
                "Existing feature directory was created with a different "
                "manifest, encoder, sampling or runtime configuration. Use "
                "a new output directory; --overwrite cannot mix configs."
            )
    _atomic_json(
        run_state_path,
        {
            "status": "incomplete",
            "fingerprint": configuration["fingerprint"],
            "configuration": configuration,
        },
    )

    started = time.monotonic()
    completed_patients = 0
    completed_tiles = 0
    skipped_patients = 0
    for patient_index, (patient_id, all_rows) in enumerate(
        patients.items(), start=1
    ):
        rows = _stable_patient_sample(
            all_rows, max_tiles_per_patient, seed
        )
        target = output_dir / rows[0].split / f"{patient_id}.npz"
        if target.exists() and not overwrite:
            try:
                completed_tiles += _validate_existing_feature_file(
                    target,
                    rows=rows,
                    expected_dimension=FEATURE_DIMENSION,
                    expected_fingerprint=configuration["fingerprint"],
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    "Existing patient archive failed strict resume "
                    f"validation: {exc}. Re-run with --overwrite to rebuild "
                    "the same configuration, or use a new output directory."
                ) from exc
            completed_patients += 1
            skipped_patients += 1
            continue

        loader = DataLoader(
            TileDataset(rows, transform),
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=use_amp,
            persistent_workers=workers > 0,
        )
        patient_features: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for images, _ in loader:
                images = images.to(device, non_blocking=True)
                context = (
                    torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=True,
                    )
                    if use_amp
                    else nullcontext()
                )
                with context:
                    feature_tensor = model(images)
                patient_features.append(
                    feature_tensor.detach()
                    .float()
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
        feature_array = np.concatenate(patient_features, axis=0)
        if feature_array.shape != (len(rows), FEATURE_DIMENSION):
            raise RuntimeError(
                f"Unexpected features for {patient_id}: {feature_array.shape}"
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                features=feature_array,
                patient_id=np.asarray(patient_id),
                label=np.asarray(rows[0].label, dtype=np.int64),
                split=np.asarray(rows[0].split),
                slide_ids=np.asarray([row.slide_id for row in rows]),
                paths=np.asarray([row.path for row in rows]),
                x=np.asarray(
                    [row.x if row.x is not None else -1 for row in rows],
                    dtype=np.int64,
                ),
                y=np.asarray(
                    [row.y if row.y is not None else -1 for row in rows],
                    dtype=np.int64,
                ),
                feature_schema_version=np.asarray(
                    FEATURE_ARCHIVE_SCHEMA_VERSION, dtype=np.int64
                ),
                config_fingerprint=np.asarray(
                    configuration["fingerprint"]
                ),
            )
        os.replace(temporary, target)
        _validate_existing_feature_file(
            target,
            rows=rows,
            expected_dimension=FEATURE_DIMENSION,
            expected_fingerprint=configuration["fingerprint"],
        )
        completed_tiles += len(rows)
        completed_patients += 1
        elapsed = time.monotonic() - started
        if patient_index == 1 or patient_index % 10 == 0:
            print(
                f"FEATURES patients={completed_patients}/{len(patients)} "
                f"tiles={completed_tiles} "
                f"tiles_per_second={completed_tiles / max(elapsed, 1e-6):.1f}",
                flush=True,
            )

    result = {
        "patients": completed_patients,
        "tiles": completed_tiles,
        "skipped_patients": skipped_patients,
        "elapsed_seconds": time.monotonic() - started,
        "output_dir": str(output_dir),
        "fingerprint": configuration["fingerprint"],
        "status": "complete",
    }
    complete_metadata = {
        **configuration,
        "status": "complete",
        "result": result,
    }
    _atomic_json(metadata_path, complete_metadata)
    _atomic_json(output_dir / "feature_summary.json", result)
    _atomic_json(
        run_state_path,
        {
            "status": "complete",
            "fingerprint": configuration["fingerprint"],
            "configuration": configuration,
            "result": result,
        },
    )
    return result
