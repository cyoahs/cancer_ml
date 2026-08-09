from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crc_msi import experiment


class DeterminismMetadataTests(unittest.TestCase):
    def test_active_run_records_determinism_in_both_metadata_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)

            def fake_run_experiment(**kwargs):
                payload = {"environment": {"python": "test"}}
                for name in ("run_metadata.json", "experiment_results.json"):
                    (output_dir / name).write_text(
                        json.dumps(payload), encoding="utf-8"
                    )
                return payload

            with patch.object(
                experiment,
                "_ACTIVE_RUN_EXPERIMENT",
                side_effect=fake_run_experiment,
            ), patch.dict(
                os.environ,
                {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                clear=False,
            ):
                result = experiment.run_experiment(output_dir=output_dir)

            expected_keys = {
                "CUBLAS_WORKSPACE_CONFIG",
                "deterministic_algorithms_enabled",
                "deterministic_algorithms_warn_only",
                "cudnn_enabled",
                "cudnn_deterministic",
                "cudnn_benchmark",
            }
            self.assertTrue(expected_keys.issubset(result["environment"]))
            self.assertEqual(
                result["environment"]["CUBLAS_WORKSPACE_CONFIG"],
                ":4096:8",
            )
            for name in ("run_metadata.json", "experiment_results.json"):
                payload = json.loads(
                    (output_dir / name).read_text(encoding="utf-8")
                )
                self.assertTrue(expected_keys.issubset(payload["environment"]))
                self.assertEqual(
                    payload["environment"]["CUBLAS_WORKSPACE_CONFIG"],
                    ":4096:8",
                )


if __name__ == "__main__":
    unittest.main()