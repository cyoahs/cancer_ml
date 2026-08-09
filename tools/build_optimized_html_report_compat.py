from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_optimized_html_report_scores as implementation


DEFAULT_OUTPUT = implementation.DEFAULT_OUTPUT
RESULT_DIR = implementation.RESULT_DIR

_original_read_json = implementation.context.implementation.base.read_json


def _read_json_compat(path: Path) -> dict[str, Any]:
    """Bridge pre/post-finalizer score names without changing source JSON."""
    data = _original_read_json(path)
    for result in data.get("results", []):
        if (
            "modeling_oof_selection_score" not in result
            and "modeling_oof_refit_score" in result
        ):
            result["modeling_oof_selection_score"] = result[
                "modeling_oof_refit_score"
            ]
    return data


implementation.context.implementation.base.read_json = _read_json_compat


def build_report(output_dir: Path) -> dict[str, Any]:
    return implementation.build_report(output_dir)


def main() -> None:
    implementation.main()


if __name__ == "__main__":
    main()
