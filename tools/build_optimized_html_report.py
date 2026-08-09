from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_optimized_html_report_base as helper
import build_optimized_html_report_wording as implementation


DEFAULT_OUTPUT = implementation.DEFAULT_OUTPUT
RESULT_DIR = implementation.RESULT_DIR

_original_copy_and_sanitize_documents = helper._copy_and_sanitize_documents


def _copy_and_sanitize_documents(output_dir: Path) -> None:
    _original_copy_and_sanitize_documents(output_dir)
    source = RESULT_DIR / "operating_point_analysis.json"
    if not source.is_file():
        raise FileNotFoundError(source)
    target = output_dir / "documents" / source.name
    target.write_bytes(source.read_bytes())
    helper._sanitize_json_file(target)


helper._copy_and_sanitize_documents = _copy_and_sanitize_documents


def build_report(output_dir: Path) -> dict[str, Any]:
    return implementation.build_report(output_dir)


def main() -> None:
    implementation.main()


if __name__ == "__main__":
    main()
