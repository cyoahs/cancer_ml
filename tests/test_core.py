from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from crc_msi.data import (
    TileRecord,
    infer_label,
    infer_split,
    parse_coordinates,
    parse_patient_id,
    parse_slide_id,
    stratified_patient_folds,
    validate_records,
)
from crc_msi.metrics import (
    average_precision,
    binary_metrics,
    roc_auc,
    threshold_at_sensitivity,
)
from crc_msi.models import PatientBag, patient_mean_features


class DataTests(unittest.TestCase):
    def test_tcga_filename_parsing(self) -> None:
        filename = (
            "TCGA-A6-6653-01Z-00-DX1.e130666d-2681-4382-9e7a-"
            "4a4d27cb77a4_(100508,4362).jpg"
        )
        self.assertEqual(parse_patient_id(filename), "TCGA-A6-6653")
        self.assertEqual(
            parse_slide_id(filename), "TCGA-A6-6653-01Z-00-DX1"
        )
        self.assertEqual(parse_coordinates(filename), (100508, 4362))

    def test_split_and_label_are_inferred_from_directories(self) -> None:
        positive = Path("TRAIN") / "MSIH" / "tile.jpg"
        negative = Path("TEST") / "nonMSIH" / "tile.jpg"
        self.assertEqual(infer_split(positive), "train")
        self.assertEqual(infer_label(positive)[0], 1)
        self.assertEqual(infer_split(negative), "test")
        self.assertEqual(infer_label(negative)[0], 0)

    def test_patient_leakage_is_rejected(self) -> None:
        common = {
            "label": 1,
            "label_name": "msih",
            "patient_id": "TCGA-AA-0001",
            "slide_id": "TCGA-AA-0001-01Z-00-DX1",
            "x": 0,
            "y": 0,
        }
        records = [
            TileRecord(path="a.jpg", split="train", **common),
            TileRecord(path="b.jpg", split="test", **common),
        ]
        with self.assertRaises(RuntimeError):
            validate_records(records)

    def test_stratified_folds_have_no_overlap(self) -> None:
        labels = {
            f"P{label}-{index:02d}": label
            for label in (0, 1)
            for index in range(10)
        }
        folds = stratified_patient_folds(labels, n_splits=5, seed=7)
        observed_validation: set[str] = set()
        for training, validation in folds:
            self.assertFalse(set(training).intersection(validation))
            self.assertEqual(
                {labels[patient] for patient in validation}, {0, 1}
            )
            observed_validation.update(validation)
        self.assertEqual(observed_validation, set(labels))


class MetricTests(unittest.TestCase):
    def test_perfect_ranking(self) -> None:
        labels = np.asarray([0, 0, 1, 1])
        probabilities = np.asarray([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(roc_auc(labels, probabilities), 1.0)
        self.assertAlmostEqual(average_precision(labels, probabilities), 1.0)
        threshold = threshold_at_sensitivity(
            labels, probabilities, target_sensitivity=1.0
        )
        metrics = binary_metrics(labels, probabilities, threshold)
        self.assertAlmostEqual(metrics.sensitivity, 1.0)
        self.assertAlmostEqual(metrics.specificity, 1.0)

    def test_auc_ties(self) -> None:
        labels = np.asarray([0, 1, 0, 1])
        probabilities = np.asarray([0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(roc_auc(labels, probabilities), 0.5)


class PoolingTests(unittest.TestCase):
    def test_slides_are_equally_weighted_within_patient(self) -> None:
        bag = PatientBag(
            patient_id="P1",
            label=0,
            split="train",
            features=torch.tensor([[0.0], [0.0], [10.0]]),
            slide_ids=np.asarray(["S1", "S1", "S2"]),
            paths=np.asarray(["a", "b", "c"]),
        )
        pooled = patient_mean_features([bag])
        self.assertAlmostEqual(float(pooled.item()), 5.0)


if __name__ == "__main__":
    unittest.main()
