from __future__ import annotations

import json
import unittest

import numpy as np
import torch

from crc_msi.__main__ import build_parser
from crc_msi.experiment import (
    calibrate_final_logits,
    stratified_calibration_split,
)
from crc_msi.metrics import calibration_intercept_slope
from crc_msi.models import PatientBag


def bag(index: int, label: int) -> PatientBag:
    return PatientBag(
        patient_id=f"P-{label}-{index:03d}",
        label=label,
        split="train",
        features=torch.zeros((2, 3)),
        slide_ids=np.asarray(["S", "S"]),
        paths=np.asarray(["a", "b"]),
    )


class CalibrationIsolationTests(unittest.TestCase):
    def test_split_is_stratified_deterministic_and_disjoint(self) -> None:
        bags = [bag(i, label) for label in (0, 1) for i in range(15)]
        modeling_a, calibration_a = stratified_calibration_split(
            bags, fraction=0.2, seed=37
        )
        modeling_b, calibration_b = stratified_calibration_split(
            bags, fraction=0.2, seed=37
        )
        self.assertEqual(
            [item.patient_id for item in calibration_a],
            [item.patient_id for item in calibration_b],
        )
        self.assertFalse(
            {item.patient_id for item in modeling_a}
            & {item.patient_id for item in calibration_a}
        )
        self.assertEqual(
            [sum(item.label == label for item in calibration_a) for label in (0, 1)],
            [3, 3],
        )

    def test_same_platt_scale_is_applied_to_calibration_and_test(self) -> None:
        result = calibrate_final_logits(
            np.asarray([-1.5, -0.2, 0.2, 1.5]),
            np.asarray([0, 0, 1, 1]),
            np.asarray([-1.5, 0.2, 1.5]),
            target_sensitivity=0.95,
        )
        # Identical final-model logits must map to identical probabilities,
        # regardless of whether the patient belongs to calibration or TEST.
        self.assertAlmostEqual(
            result["calibration_probabilities"][0],
            result["test_probabilities"][0],
        )
        self.assertAlmostEqual(
            result["calibration_probabilities"][2],
            result["test_probabilities"][1],
        )
        self.assertAlmostEqual(
            result["calibration_probabilities"][3],
            result["test_probabilities"][2],
        )


class CalibrationAssessmentTests(unittest.TestCase):
    def test_single_class_is_json_safe_not_estimable(self) -> None:
        result = calibration_intercept_slope([1, 1], [0.2, 0.8])
        self.assertEqual(result["status"], "not_estimable")
        self.assertIsNone(result["intercept"])
        self.assertIsNone(result["slope"])
        json.dumps(result, allow_nan=False)

    def test_complete_separation_is_not_estimable(self) -> None:
        result = calibration_intercept_slope(
            [0, 0, 1, 1], [0.01, 0.02, 0.98, 0.99]
        )
        self.assertEqual(result["status"], "not_estimable")
        json.dumps(result, allow_nan=False)


class CliDefaultTests(unittest.TestCase):
    def test_reproducible_defaults(self) -> None:
        features = build_parser().parse_args(["features"])
        self.assertEqual(features.batch_size, 32)
        self.assertEqual(features.seed, 20260725)
        train = build_parser().parse_args(["train"])
        self.assertEqual(train.seed, 20260725)
        self.assertAlmostEqual(train.target_sensitivity, 0.95)


if __name__ == "__main__":
    unittest.main()
