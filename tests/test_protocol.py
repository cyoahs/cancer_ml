from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from crc_msi.data import TileRecord
from crc_msi.features import (
    _resolve_record_paths,
    _validate_existing_feature_file,
)
from crc_msi.metrics import (
    average_precision,
    bootstrap_intervals,
    paired_bootstrap_difference,
)


class MetricProtocolTests(unittest.TestCase):
    def test_average_precision_groups_tied_scores(self) -> None:
        self.assertAlmostEqual(
            average_precision([1, 0], [0.5, 0.5]), 0.5
        )

    def test_bootstrap_handles_no_negative_predictions(self) -> None:
        intervals = bootstrap_intervals(
            [0, 1],
            [0.9, 0.9],
            threshold=0.0,
            repetitions=20,
            seed=7,
        )
        self.assertEqual(intervals["npv"]["value"], 0.0)
        self.assertEqual(intervals["npv"]["lower"], 0.0)

    def test_paired_bootstrap_is_zero_for_identical_models(self) -> None:
        result = paired_bootstrap_difference(
            [0, 0, 1, 1],
            [0.1, 0.2, 0.8, 0.9],
            [0.1, 0.2, 0.8, 0.9],
            repetitions=20,
            seed=11,
        )
        self.assertAlmostEqual(result["value"], 0.0)
        self.assertAlmostEqual(result["lower"], 0.0)
        self.assertAlmostEqual(result["upper"], 0.0)


class FeatureResumeTests(unittest.TestCase):
    def _record(self, path: str) -> TileRecord:
        return TileRecord(
            path=path,
            split="train",
            label=1,
            label_name="msih",
            patient_id="TCGA-AA-0001",
            slide_id="TCGA-AA-0001-01Z-00-DX1",
            x=1,
            y=2,
        )

    def test_relative_path_is_resolved_from_manifest_ancestor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tile = root / "data" / "tiles" / "tile.jpg"
            tile.parent.mkdir(parents=True)
            tile.write_bytes(b"placeholder")
            manifest = root / "data" / "manifests" / "tiles.csv"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("", encoding="utf-8")
            records = _resolve_record_paths(
                [self._record("data/tiles/tile.jpg")], manifest
            )
            self.assertEqual(Path(records[0].path), tile.resolve())

    def test_invalid_existing_feature_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "bad.npz"
            np.savez_compressed(
                target,
                features=np.zeros((1, 17), dtype=np.float16),
                patient_id=np.asarray("WRONG"),
                label=np.asarray(0),
                split=np.asarray("test"),
                slide_ids=np.asarray(["wrong"]),
                paths=np.asarray(["wrong"]),
                x=np.asarray([0]),
                y=np.asarray([0]),
            )
            with self.assertRaises(RuntimeError):
                _validate_existing_feature_file(
                    target,
                    rows=[self._record("tile.jpg")],
                    expected_dimension=2048,
                )


if __name__ == "__main__":
    unittest.main()
