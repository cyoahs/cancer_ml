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


def build_report(output_dir: Path) -> dict[str, Any]:
    return implementation.build_report(output_dir)


def main() -> None:
    implementation.main()


if __name__ == "__main__":
    main()
