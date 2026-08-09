from __future__ import annotations

from pathlib import Path

from . import experiment_stable_legacy as _stable
from .experiment_complete_legacy import *  # noqa: F401,F403
from .experiment_complete_legacy import write_markdown_report as _complete_report


def write_markdown_report(path, *, metadata, results, comparison):
    _complete_report(
        path, metadata=metadata, results=results, comparison=comparison
    )
    descriptions: list[str] = []
    for result in results:
        assessment = result["predefined_test_calibration"]
        model = _stable._core.MODEL_LABELS[result["model"]]
        if assessment.get("status") == "ok":
            text = (
                f"截距 {assessment['intercept']:.3f}、"
                f"斜率 {assessment['slope']:.3f}"
            )
        else:
            text = (
                "不可估；原因："
                f"{assessment.get('reason', '未提供结构化原因')}"
            )
        descriptions.append(
            f"- **{model} 的 TEST 描述性校准评估**：{text}。"
        )
    target = "\n\n目标 calibration 灵敏度为"
    content = Path(path).read_text(encoding="utf-8")
    if target not in content:
        raise RuntimeError("Could not locate report work-point section")
    insertion = (
        "\n\nTEST calibration intercept/slope 只用于冻结预测的描述性评估，"
        "不参与 Platt 拟合或阈值选择。\n\n"
        + "\n".join(descriptions)
    )
    content = content.replace(target, insertion + target, 1)
    Path(path).write_text(content, encoding="utf-8")


_stable._core.write_markdown_report = write_markdown_report
