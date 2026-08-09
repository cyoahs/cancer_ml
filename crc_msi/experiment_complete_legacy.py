from __future__ import annotations

from pathlib import Path

from . import experiment_stable_legacy as _stable
from .experiment_font_legacy import *  # noqa: F401,F403


def _ci(result: dict, metric: str) -> str:
    interval = result["predefined_test_95ci"][metric]
    return (
        f"{interval['value']:.3f} "
        f"({interval['lower']:.3f}–{interval['upper']:.3f})"
    )


def _group_line(label: str, summary: dict) -> str:
    return (
        f"- {label}：{summary['patients']} 例，MSI-H "
        f"{summary['positives']} 例，{summary['tiles']} 个图块；"
        f"<10 图块患者 {summary['patients_below_10_tiles']} 例。"
    )


def _fit_description(result: dict) -> str:
    fit = result.get("platt_calibration_fit", {})
    if fit.get("status") == "ok":
        return (
            f"status=ok，{fit.get('iterations')} 次迭代，"
            f"slope={fit.get('slope'):.4f}，"
            f"intercept={fit.get('intercept'):.4f}"
        )
    return (
        f"status={fit.get('status', 'unknown')}，"
        f"reason={fit.get('reason', '未记录')}；使用 identity-sigmoid 回退"
    )


def write_markdown_report(
    path: Path,
    *,
    metadata: dict,
    results: list[dict],
    comparison: dict,
) -> None:
    modeling = metadata["data"]["modeling"]
    calibration = metadata["data"]["calibration_holdout"]
    test = metadata["data"]["test"]
    target = 100 * metadata["target_sensitivity"]
    lines = [
        "# TCGA-CRC-DX 患者级 MSI-H 预测实验报告",
        "",
        "## 实验定位与数据构成",
        "",
        "本实验使用 Kather 团队公开的 TCGA-CRC-DX 肿瘤图块，开展独立"
        "再分析与方法扩展；阳性为 MSI-H，阴性为 non-MSI-H（MSS 与 MSI-L"
        "合并）。它不是 Kather 2019 ResNet18 图块分类器的严格复现，也不是"
        "跨中心外部临床验证。",
        "",
        _group_line("建模集（modeling）", modeling),
        _group_line("独立校准集（calibration holdout）", calibration),
        _group_line("发布者预定义测试集（TEST）", test),
        "",
        "原 TRAIN 先以固定随机种子按类别留出 20% 校准患者。所有嵌套"
        "交叉验证、训练轮数选择和最终模型拟合仅使用 modeling；OOF 预测"
        "只描述 modeling 的开发性能。同一个最终模型预测 calibration 与 "
        "TEST，Platt 参数和工作点仅由 calibration 确定，随后不作改动地"
        "应用于 TEST。",
        "",
        "## 模型与推理",
        "",
        "- 编码器为冻结的 ImageNet Inception-v3；每个图块提取 2048 维特征。",
        "- 基线为患者内切片（slide）等权均值池化后接逻辑回归，避免图块较多"
        "的切片获得不成比例的患者权重。",
        "- 主模型为 gated-attention MIL。训练和患者级预测均将 bag 上限固定为"
        "512 个实例；预测使用 5 次确定性 capped-bag 子采样并取平均。",
        "- 图块继承患者 MSI 标签，属于弱监督标签，不是图块级病理真值。",
        "",
        "## 预定义 TEST 患者级结果",
        "",
        "括号内为患者级分层 percentile bootstrap 95% CI。",
        "",
        "| 模型 | AUROC (95% CI) | AUPRC (95% CI) | 灵敏度 (95% CI) | "
        "特异度 (95% CI) | Brier (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {_stable._core.MODEL_LABELS[result['model']]} | "
            f"{_ci(result, 'auroc')} | {_ci(result, 'auprc')} | "
            f"{_ci(result, 'sensitivity')} | {_ci(result, 'specificity')} | "
            f"{_ci(result, 'brier')} |"
        )
    lines.extend(["", "### 固定工作点、混淆矩阵与预测值", ""])
    for result in results:
        metrics = result["predefined_test_metrics"]
        threshold = result["threshold_from_calibration_holdout"]
        lines.append(
            f"- **{_stable._core.MODEL_LABELS[result['model']]}**："
            f"calibration 阈值 {threshold:.4f}；TP/FP/TN/FN = "
            f"{metrics['tp']}/{metrics['fp']}/{metrics['tn']}/"
            f"{metrics['fn']}；PPV {metrics['ppv']:.3f}，"
            f"NPV {metrics['npv']:.3f}。"
        )
    lines.extend(
        [
            "",
            f"目标 calibration 灵敏度为 {target:.0f}%。由于校准集样本量有限，"
            "可达到的灵敏度只能以阳性患者计数为单位离散变化，因此这是离散"
            "经验工作点，不应解读为总体灵敏度恰好等于目标值。",
            "",
            "### 患者级配对模型比较",
            "",
            "差值定义为 gated-attention MIL − slide 等权均值池化基线；在相同"
            "TEST 患者上进行分层配对 bootstrap：",
            "",
            f"- AUROC 差值 {comparison['auroc']['value']:.3f} "
            f"(95% CI {comparison['auroc']['lower']:.3f}–"
            f"{comparison['auroc']['upper']:.3f})；描述性双侧符号概率 "
            f"{comparison['auroc']['p_two_sided']:.3f}。",
            f"- AUPRC 差值 {comparison['auprc']['value']:.3f} "
            f"(95% CI {comparison['auprc']['lower']:.3f}–"
            f"{comparison['auprc']['upper']:.3f})；描述性双侧符号概率 "
            f"{comparison['auprc']['p_two_sided']:.3f}。",
            "",
            "## Platt 校准与不确定性",
            "",
            "校准器采用预先固定的 Platt 类别计数目标平滑，并对斜率施加 "
            "`L2=1e-4` 正则；使用阻尼 Newton 法和回溯线搜索。该方法在"
            "calibration 完全分离时仍产生有限系数。若输入检查或优化失败，"
            "程序明确记录 `fallback_identity` 并保守使用未经再校准的 sigmoid"
            "概率，不静默接受发散参数。",
            "",
        ]
    )
    for result in results:
        lines.append(
            f"- **{_stable._core.MODEL_LABELS[result['model']]}**："
            f"{_fit_description(result)}。"
        )
    lines.extend(
        [
            "",
            "TEST 的 95% CI 只对当前 TEST 患者进行条件式患者 bootstrap；"
            "它不包含 calibration holdout 的抽样不确定性、阈值/Platt 参数"
            "选择不确定性，也不包含重新训练模型造成的不确定性。因此区间可能"
            "偏窄，尤其不应把工作点指标视为完整的部署不确定性评估。",
            "",
            "## 数据处理与解释边界",
            "",
            "- 公开图块来自人工圈定的肿瘤区域，512×512 px、0.5 µm/px，并已"
            "由发布者执行 Macenko 颜色标准化。",
            "- 发布的 TRAIN 图块经过按标签欠采样平衡；TEST 图块未欠采样。"
            "AUPRC、PPV 与 NPV 会随患者级 MSI-H 患病率变化。",
            "- 结果不代表原始 WSI 自动肿瘤检测、跨扫描仪/染色中心泛化或本院"
            "外部验证，不能替代 MMR-IHC、MSI-PCR 或 NGS。",
            "- MIL 的 attention CSV 使用最终模型对完整 bag 进行一次独立探索性"
            "打分；它并不是 5 次 capped-bag 子采样患者预测过程的逐图块忠实"
            "解释。高 attention 图块仅供探索性质控，不能视为病灶边界、病理"
            "真值、因果机制或治疗反应证据。",
            "- 零分母分类指标按 `zero_division=0` 处理。",
            "",
            "## 主要参考",
            "",
            "- Kather JN, et al. *Nature Medicine*. 2019. "
            "doi:10.1038/s41591-019-0462-y.",
            "- Ilse M, et al. Attention-based Deep Multiple Instance Learning. "
            "ICML 2018.",
            "- Macenko M, et al. ISBI 2009. "
            "doi:10.1109/ISBI.2009.5193250.",
            "- Platt J. Probabilistic Outputs for Support Vector Machines and "
            "Comparisons to Regularized Likelihood Methods. 1999.",
            "- 数据集：Zenodo 3832231，doi:10.5281/zenodo.3832231，CC BY 4.0。",
            "",
        ]
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


_stable._core.write_markdown_report = write_markdown_report
