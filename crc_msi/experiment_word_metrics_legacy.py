from __future__ import annotations

from pathlib import Path

from . import experiment_stable_legacy as _stable
from .experiment_test_calibration_legacy import *  # noqa: F401,F403
from .experiment_test_calibration_legacy import (
    write_markdown_report as _calibration_report,
)


def write_markdown_report(path, *, metadata, results, comparison):
    _calibration_report(
        path, metadata=metadata, results=results, comparison=comparison
    )
    content = Path(path).read_text(encoding="utf-8")
    content = content.replace(
        "AUROC (95% CI) | AUPRC (95% CI) | 灵敏度 (95% CI)",
        "AUROC/AUC (95% CI) | AUPRC (95% CI) | 灵敏度/Recall (95% CI)",
        1,
    )
    for result in results:
        metrics = result["predefined_test_metrics"]
        old = (
            f"；PPV {metrics['ppv']:.3f}，"
            f"NPV {metrics['npv']:.3f}。"
        )
        new = (
            f"；Precision (PPV) {metrics['ppv']:.3f}，"
            f"Recall (Sensitivity) {metrics['sensitivity']:.3f}，"
            f"Accuracy {metrics['accuracy']:.3f}，"
            f"F1 {metrics['f1']:.3f}，"
            f"NPV {metrics['npv']:.3f}。"
        )
        if old not in content:
            raise RuntimeError(
                f"Could not locate work-point metrics for {result['model']}"
            )
        content = content.replace(old, new, 1)
    Path(path).write_text(content, encoding="utf-8")


_stable._core.write_markdown_report = write_markdown_report
