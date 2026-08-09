from __future__ import annotations

import json
import unittest

import numpy as np

from crc_msi.experiment import calibrate_final_logits


class StablePlattTests(unittest.TestCase):
    def test_complete_separation_has_finite_prespecified_fit(self) -> None:
        result = calibrate_final_logits(
            np.asarray([-20.0, -10.0, 10.0, 20.0]),
            np.asarray([0, 0, 1, 1]),
            np.asarray([-100.0, 0.0, 100.0]),
            target_sensitivity=0.95,
        )
        fit = result["fit"]
        self.assertEqual(fit["status"], "ok")
        self.assertTrue(fit["converged"])
        self.assertTrue(np.isfinite(result["slope"]))
        self.assertTrue(np.isfinite(result["intercept"]))
        self.assertTrue(np.all(np.isfinite(result["test_probabilities"])))
        self.assertTrue(
            np.all((result["test_probabilities"] >= 0.0)
                   & (result["test_probabilities"] <= 1.0))
        )
        json.dumps(fit, allow_nan=False)

    def test_invalid_fit_uses_explicit_identity_fallback(self) -> None:
        result = calibrate_final_logits(
            np.asarray([0.0, 1.0]),
            np.asarray([1, 1]),
            np.asarray([-1.0, 1.0]),
            target_sensitivity=0.95,
        )
        self.assertEqual(result["fit"]["status"], "fallback_identity")
        self.assertEqual(result["slope"], 1.0)
        self.assertEqual(result["intercept"], 0.0)
        self.assertIn("both", result["fit"]["reason"])
        json.dumps(result["fit"], allow_nan=False)


if __name__ == "__main__":
    unittest.main()
