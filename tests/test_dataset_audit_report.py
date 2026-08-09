from __future__ import annotations

import unittest

from crc_msi.experiment import dataset_totals


class DatasetAuditReportTests(unittest.TestCase):
    def test_patient_tile_and_below_ten_totals(self) -> None:
        metadata = {
            "data": {
                "modeling": {
                    "patients": 200,
                    "tiles": 1000,
                    "patients_below_10_tiles": 5,
                },
                "calibration_holdout": {
                    "patients": 60,
                    "tiles": 300,
                    "patients_below_10_tiles": 2,
                },
                "test": {
                    "patients": 100,
                    "tiles": 700,
                    "patients_below_10_tiles": 2,
                },
            }
        }
        result = dataset_totals(metadata)
        self.assertEqual(result["train_patients"], 260)
        self.assertEqual(result["train_below_10"], 7)
        self.assertEqual(result["test_below_10"], 2)
        self.assertEqual(result["all_patients"], 360)
        self.assertEqual(result["all_tiles"], 2000)


if __name__ == "__main__":
    unittest.main()
