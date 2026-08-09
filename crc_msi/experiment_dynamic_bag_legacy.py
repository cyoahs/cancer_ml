from __future__ import annotations

from pathlib import Path

from . import experiment_stable_legacy as _stable
from .experiment_word_metrics_legacy import *  # noqa: F401,F403
from .experiment_word_metrics_legacy import (
    write_markdown_report as _word_metrics_report,
)


def describe_mil_bag_protocol(metadata: dict) -> dict:
    group_names = ("modeling", "calibration_holdout", "test")
    observed_max = max(
        int(metadata["data"][name]["tiles_per_patient_max"])
        for name in group_names
    )
    cap = metadata.get("max_instances")
    repeats = int(metadata.get("evaluation_repeats", 1))
    cap_triggered = cap is not None and observed_max > int(cap)
    if not cap_triggered:
        cap_text = "不设上限" if cap is None else f"预设上限 {int(cap)}"
        model_text = (
            "- 主模型为 gated-attention MIL。三组患者观测到的最大 bag 为 "
            f"{observed_max} 个图块，{cap_text}，因此上限未触发；每次推理均"
            f"使用同一完整 bag，预设的 {repeats} 次确定性重复得到相同结果，"
            "数值上等价于一次完整 bag 推理。"
        )
        attention_text = (
            "- MIL 的 attention CSV 使用与患者预测相同的完整 bag；本次不存在"
            "因 capped 子采样造成的预测/attention 实例集合差异。但 attention "
            "仍只供探索性质控，不能视为病灶边界、病理真值、因果机制或治疗"
            "反应证据。"
        )
    else:
        model_text = (
            "- 主模型为 gated-attention MIL。三组患者观测到的最大 bag 为 "
            f"{observed_max} 个图块，超过预设上限 {int(cap)}；训练和患者级预测"
            f"使用 capped bag，预测为 {repeats} 次确定性子采样的平均。"
        )
        attention_text = (
            "- MIL 的 attention CSV 使用最终模型对完整 bag 进行一次独立探索性"
            f"打分；它不等同于 {repeats} 次 capped-bag 子采样患者预测所使用的"
            "实例集合。高 attention 图块仅供探索性质控，不能视为病灶边界、"
            "病理真值、因果机制或治疗反应证据。"
        )
    return {
        "cap_triggered": cap_triggered,
        "observed_max_tiles_per_patient": observed_max,
        "max_instances": cap,
        "evaluation_repeats": repeats,
        "model_text": model_text,
        "attention_text": attention_text,
    }


def write_markdown_report(path, *, metadata, results, comparison):
    _word_metrics_report(
        path, metadata=metadata, results=results, comparison=comparison
    )
    protocol = describe_mil_bag_protocol(metadata)
    content = Path(path).read_text(encoding="utf-8")
    fixed_model = (
        "- 主模型为 gated-attention MIL。训练和患者级预测均将 bag 上限固定为"
        "512 个实例；预测使用 5 次确定性 capped-bag 子采样并取平均。"
    )
    fixed_attention = (
        "- MIL 的 attention CSV 使用最终模型对完整 bag 进行一次独立探索性"
        "打分；它并不是 5 次 capped-bag 子采样患者预测过程的逐图块忠实"
        "解释。高 attention 图块仅供探索性质控，不能视为病灶边界、病理"
        "真值、因果机制或治疗反应证据。"
    )
    if fixed_model not in content or fixed_attention not in content:
        raise RuntimeError("Could not locate fixed MIL bag-report wording")
    content = content.replace(fixed_model, protocol["model_text"], 1)
    content = content.replace(fixed_attention, protocol["attention_text"], 1)
    Path(path).write_text(content, encoding="utf-8")


_stable._core.write_markdown_report = write_markdown_report
