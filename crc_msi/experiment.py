from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from . import experiment_stable_legacy as _stable
from .experiment_dynamic_bag_legacy import *  # noqa: F401,F403
from .experiment_dynamic_bag_legacy import (
    write_markdown_report as _dynamic_bag_report,
)


def dataset_totals(metadata: dict) -> dict:
    modeling = metadata["data"]["modeling"]
    calibration = metadata["data"]["calibration_holdout"]
    test = metadata["data"]["test"]
    train_patients = int(modeling["patients"] + calibration["patients"])
    train_tiles = int(modeling["tiles"] + calibration["tiles"])
    train_below_10 = int(
        modeling["patients_below_10_tiles"]
        + calibration["patients_below_10_tiles"]
    )
    return {
        "train_patients": train_patients,
        "train_tiles": train_tiles,
        "train_below_10": train_below_10,
        "test_patients": int(test["patients"]),
        "test_tiles": int(test["tiles"]),
        "test_below_10": int(test["patients_below_10_tiles"]),
        "all_patients": int(train_patients + test["patients"]),
        "all_tiles": int(train_tiles + test["tiles"]),
    }


def write_markdown_report(path, *, metadata, results, comparison):
    _dynamic_bag_report(
        path, metadata=metadata, results=results, comparison=comparison
    )
    content = Path(path).read_text(encoding="utf-8")
    data = metadata["data"]
    for name in ("modeling", "calibration_holdout", "test"):
        count = data[name]["patients_below_10_tiles"]
        old = f"；<10 图块患者 {count} 例。"
        new = (
            f"；患者总图块数 <10 且仍纳入本分析 {count} 例。"
        )
        if old not in content:
            raise RuntimeError(f"Could not locate <10 count for {name}")
        content = content.replace(old, new, 1)
    totals = dataset_totals(metadata)
    marker = "\n\n原 TRAIN 先以固定随机种子"
    insertion = (
        "\n\n- **数据总计**：原 TRAIN "
        f"{totals['train_patients']} 名患者、{totals['train_tiles']} 个图块"
        f"（其中患者总图块数 <10 者 {totals['train_below_10']} 名）；"
        f"TEST {totals['test_patients']} 名患者、{totals['test_tiles']} 个图块"
        f"（其中患者总图块数 <10 者 {totals['test_below_10']} 名）；"
        f"合计 {totals['all_patients']} 名患者、{totals['all_tiles']} 个图块。"
        "\n\n这里的“<10”按患者在发布数据中的全部图块总数统计，这些患者仍"
        "纳入本分析；它不是 Kather 原论文按单张切片图块数 <10 所采用的"
        "排除口径，二者不能混同。"
    )
    if marker not in content:
        raise RuntimeError("Could not locate dataset protocol paragraph")
    content = content.replace(marker, insertion + marker, 1)
    Path(path).write_text(content, encoding="utf-8")


_stable._core.write_markdown_report = write_markdown_report

_ACTIVE_RUN_EXPERIMENT = run_experiment


def _determinism_environment_snapshot() -> dict:
    warn_only = getattr(
        torch, "is_deterministic_algorithms_warn_only_enabled", None
    )
    return {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"
        ),
        "deterministic_algorithms_enabled": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "deterministic_algorithms_warn_only": (
            bool(warn_only()) if callable(warn_only) else None
        ),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def _record_determinism_environment(path: Path, snapshot: dict) -> None:
    if not path.exists():
        raise RuntimeError(f"Expected experiment metadata file is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.setdefault("environment", {}).update(snapshot)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run_experiment(**kwargs):
    result = _ACTIVE_RUN_EXPERIMENT(**kwargs)
    snapshot = _determinism_environment_snapshot()
    result.setdefault("environment", {}).update(snapshot)
    output_dir = Path(kwargs["output_dir"])
    for name in ("run_metadata.json", "experiment_results.json"):
        _record_determinism_environment(output_dir / name, snapshot)
    return result
