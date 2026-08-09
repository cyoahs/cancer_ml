from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib import font_manager

from .experiment_stable_legacy import *  # noqa: F401,F403


def _configure_diagnostic_fonts() -> str:
    """Prefer an installed Windows CJK font, with a portable fallback."""
    candidates = (
        ("Microsoft YaHei", Path("C:/Windows/Fonts/msyh.ttc")),
        ("SimHei", Path("C:/Windows/Fonts/simhei.ttf")),
    )
    selected = "DejaVu Sans"
    for family, path in candidates:
        if path.exists():
            try:
                font_manager.fontManager.addfont(str(path))
                selected = family
                break
            except (OSError, RuntimeError, ValueError):
                continue
    matplotlib.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return selected


DIAGNOSTIC_FONT_FAMILY = _configure_diagnostic_fonts()
