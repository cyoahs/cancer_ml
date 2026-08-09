from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time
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


class TileDataset(Dataset):
    def __init__(self, records: list[TileRecord], transform) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        path = Path(record.path)
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_patient_sample(
    rows: list[TileRecord], maximum: int | None, seed: int
) -> list[TileRecord]:
    if maximum is None or maximum <= 0 or len(rows) <= maximum:
        return rows
    stable = int(hashlib.sha1(rows[0].patient_id.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed + stable)
    selected = rng.sample(range(len(rows)), maximum)
    return [rows[index] for index in sorted(selected)]


def create_inception_encoder(
    pretrained: bool = True,
) -> tuple[nn.Module, transforms.Compose, dict]:
    weights = (
        Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
    )
    model = inception_v3(weights=weights, aux_logits=True)
    model.fc = nn.Identity()
    model.eval()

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
        "pretrained": pretrained,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision_version,
        "python_version": platform.python_version(),
        "resize": [299, 299],
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
    }
    if weights is not None:
        metadata["weights"] = str(weights)
        metadata["weights_url"] = weights.url
        checkpoint_name = Path(urlparse(weights.url).path).name
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / checkpoint_name
        if checkpoint.exists():
            metadata["weights_sha256"] = _sha256(checkpoint)
            metadata["weights_path"] = str(checkpoint)
    return model, transform, metadata


def extract_patient_features(
    *,
    manifest_path: Path,
    output_dir: Path,
    device: str = "cuda",
    batch_size: int = 48,
    workers: int = 4,
    max_tiles_per_patient: int | None = None,
    seed: int = 2025,
    pretrained: bool = True,
    overwrite: bool = False,
) -> dict:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    records = read_manifest(manifest_path)
    patients = group_by_patient(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, transform, metadata = create_inception_encoder(pretrained=pretrained)
    model = model.to(device)
    use_amp = device.startswith("cuda")

    metadata.update(
        {
            "manifest": str(manifest_path.resolve()),
            "device": device,
            "batch_size": batch_size,
            "loader_workers": workers,
            "max_tiles_per_patient": max_tiles_per_patient,
            "seed": seed,
        }
    )
    (output_dir / "encoder_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    started = time.monotonic()
    completed_patients = 0
    completed_tiles = 0
    skipped_patients = 0

    for patient_index, (patient_id, all_rows) in enumerate(
        patients.items(), start=1
    ):
        target = output_dir / all_rows[0].split / f"{patient_id}.npz"
        if target.exists() and not overwrite:
            with np.load(target, allow_pickle=False) as existing:
                feature_count = int(existing["features"].shape[0])
            completed_tiles += feature_count
            completed_patients += 1
            skipped_patients += 1
            continue

        rows = _stable_patient_sample(all_rows, max_tiles_per_patient, seed)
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
                with torch.autocast(
                    device_type="cuda" if use_amp else "cpu",
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    features = model(images)
                patient_features.append(
                    features.detach().float().cpu().numpy().astype(np.float16)
                )
        feature_array = np.concatenate(patient_features, axis=0)
        if feature_array.shape != (len(rows), 2048):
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
            )
        os.replace(temporary, target)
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
        "output_dir": str(output_dir.resolve()),
    }
    (output_dir / "feature_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result
