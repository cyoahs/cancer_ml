from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from crc_msi.data import TileRecord, write_manifest
from crc_msi.features import (
    FEATURE_ARCHIVE_SCHEMA_VERSION,
    FEATURE_DIMENSION,
    RUN_STATE_FILENAME,
    extract_patient_features,
)


class _DummyEncoder(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch = images.shape[0]
        return torch.arange(
            batch * FEATURE_DIMENSION, dtype=torch.float32
        ).reshape(batch, FEATURE_DIMENSION)


def _dummy_transform(_image: Image.Image) -> torch.Tensor:
    return torch.zeros((3, 8, 8), dtype=torch.float32)


def _dummy_encoder(*, pretrained: bool):
    return (
        _DummyEncoder(),
        _dummy_transform,
        {
            "encoder": "dummy_inception_v3",
            "feature_dimension": FEATURE_DIMENSION,
            "pretrained": False,
            "weights": "test-weights",
        },
    )


class FeatureResumeGuardTests(unittest.TestCase):
    def _fixture(self, root: Path, patients: int = 1) -> tuple[Path, list[str]]:
        records: list[TileRecord] = []
        patient_ids: list[str] = []
        for index in range(patients):
            patient_id = f"TCGA-AA-{index:04d}"
            patient_ids.append(patient_id)
            image_path = root / "images" / f"{patient_id}.jpg"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), (index, 0, 0)).save(image_path)
            records.append(
                TileRecord(
                    path=str(image_path),
                    split="train",
                    label=index % 2,
                    label_name="msih" if index % 2 else "nonmsih",
                    patient_id=patient_id,
                    slide_id=f"{patient_id}-01Z-00-DX1",
                    x=index,
                    y=index + 1,
                )
            )
        manifest = root / "tiles.csv"
        write_manifest(records, manifest)
        return manifest, patient_ids

    def _run(
        self,
        manifest: Path,
        output: Path,
        *,
        seed: int = 2025,
        overwrite: bool = False,
    ) -> dict:
        with patch(
            "crc_msi.features.create_inception_encoder",
            side_effect=_dummy_encoder,
        ):
            return extract_patient_features(
                manifest_path=manifest,
                output_dir=output,
                device="cpu",
                batch_size=2,
                workers=0,
                seed=seed,
                pretrained=False,
                overwrite=overwrite,
            )

    def test_archive_and_complete_marker_share_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, patient_ids = self._fixture(root)
            output = root / "features"

            result = self._run(manifest, output)
            state = json.loads(
                (output / RUN_STATE_FILENAME).read_text(encoding="utf-8")
            )
            metadata = json.loads(
                (output / "encoder_metadata.json").read_text(encoding="utf-8")
            )
            archive = output / "train" / f"{patient_ids[0]}.npz"
            with np.load(archive, allow_pickle=False) as payload:
                archive_fingerprint = str(
                    payload["config_fingerprint"].item()
                )
                archive_schema = int(
                    payload["feature_schema_version"].item()
                )

            self.assertEqual(state["status"], "complete")
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(
                archive_fingerprint, state["fingerprint"]
            )
            self.assertEqual(
                metadata["fingerprint"], state["fingerprint"]
            )
            self.assertEqual(
                archive_schema, FEATURE_ARCHIVE_SCHEMA_VERSION
            )

    def test_tampered_archive_is_not_silently_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, patient_ids = self._fixture(root)
            output = root / "features"
            first = self._run(manifest, output)
            target = output / "train" / f"{patient_ids[0]}.npz"

            np.savez_compressed(
                target,
                features=np.zeros((1, 17), dtype=np.float16),
                patient_id=np.asarray(patient_ids[0]),
                label=np.asarray(0, dtype=np.int64),
                split=np.asarray("train"),
                slide_ids=np.asarray([f"{patient_ids[0]}-01Z-00-DX1"]),
                paths=np.asarray(
                    [str(root / "images" / f"{patient_ids[0]}.jpg")]
                ),
                x=np.asarray([0], dtype=np.int64),
                y=np.asarray([1], dtype=np.int64),
                feature_schema_version=np.asarray(
                    FEATURE_ARCHIVE_SCHEMA_VERSION, dtype=np.int64
                ),
                config_fingerprint=np.asarray(first["fingerprint"]),
            )

            with self.assertRaisesRegex(
                RuntimeError, "strict resume validation"
            ):
                self._run(manifest, output)

    def test_configuration_change_requires_new_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, _ = self._fixture(root)
            output = root / "features"
            self._run(manifest, output, seed=2025)

            with self.assertRaisesRegex(
                RuntimeError, "different manifest, encoder, sampling"
            ):
                self._run(manifest, output, seed=2026, overwrite=True)

    def test_incomplete_same_configuration_resumes_valid_patients(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, patient_ids = self._fixture(root, patients=2)
            output = root / "features"
            first = self._run(manifest, output)

            missing = output / "train" / f"{patient_ids[1]}.npz"
            missing.unlink()
            state_path = output / RUN_STATE_FILENAME
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["status"] = "incomplete"
            state.pop("result", None)
            state_path.write_text(json.dumps(state), encoding="utf-8")

            resumed = self._run(manifest, output)
            final_state = json.loads(
                state_path.read_text(encoding="utf-8")
            )
            self.assertEqual(first["fingerprint"], resumed["fingerprint"])
            self.assertEqual(resumed["skipped_patients"], 1)
            self.assertTrue(missing.exists())
            self.assertEqual(final_state["status"], "complete")


if __name__ == "__main__":
    unittest.main()
