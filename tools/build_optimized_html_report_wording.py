from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_optimized_html_report_compat as implementation


DEFAULT_OUTPUT = implementation.DEFAULT_OUTPUT
RESULT_DIR = implementation.RESULT_DIR

_helper = implementation.implementation.context.implementation
_original_rewrite_app = _helper._rewrite_app
_original_write_readme = _helper._write_readme


def _rewrite_app(path: Path) -> None:
    _original_rewrite_app(path)
    content = path.read_text(encoding="utf-8")
    old = "在 0.95 高敏规则下"
    new = "在 calibration 目标灵敏度 ≥ 0.95 的规则下"
    if old not in content:
        raise RuntimeError("High-sensitivity wording was not found in app.js")
    path.write_text(content.replace(old, new), encoding="utf-8")


def _write_readme(output_dir: Path) -> None:
    _original_write_readme(output_dir)
    path = output_dir / "README.txt"
    content = path.read_text(encoding="utf-8")
    content = content.replace(
        "旧版主工作点为 calibration sensitivity ≥0.95，优化版主工作点为 ≥0.875",
        "旧版主工作点的 calibration 目标灵敏度 ≥0.95，"
        "优化版主工作点的 calibration 目标灵敏度 ≥0.875",
    )
    path.write_text(content, encoding="utf-8")


_helper._rewrite_app = _rewrite_app
_helper._write_readme = _write_readme


def build_report(output_dir: Path) -> dict[str, Any]:
    return implementation.build_report(output_dir)


def main() -> None:
    implementation.main()


if __name__ == "__main__":
    main()
