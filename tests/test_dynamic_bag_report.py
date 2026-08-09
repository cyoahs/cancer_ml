from __future__ import annotations

import unittest

from crc_msi.experiment import describe_mil_bag_protocol


def metadata(maximum: int, cap: int, repeats: int = 5) -> dict:
    summary = {"tiles_per_patient_max": maximum}
    return {
        "data": {
            "modeling": dict(summary),
            "calibration_holdout": dict(summary),
            "test": dict(summary),
        },
        "max_instances": cap,
        "evaluation_repeats": repeats,
    }


class DynamicBagReportTests(unittest.TestCase):
    def test_untriggered_cap_reports_equivalent_full_bag_repeats(self) -> None:
        result = describe_mil_bag_protocol(metadata(500, 512))
        self.assertFalse(result["cap_triggered"])
        self.assertIn("上限未触发", result["model_text"])
        self.assertIn("相同结果", result["model_text"])
        self.assertIn("相同的完整 bag", result["attention_text"])
        self.assertNotIn("不等同", result["attention_text"])

    def test_triggered_cap_reports_subsample_attention_difference(self) -> None:
        result = describe_mil_bag_protocol(metadata(700, 512))
        self.assertTrue(result["cap_triggered"])
        self.assertIn("超过预设上限", result["model_text"])
        self.assertIn("5 次确定性子采样", result["model_text"])
        self.assertIn("不等同", result["attention_text"])


if __name__ == "__main__":
    unittest.main()
