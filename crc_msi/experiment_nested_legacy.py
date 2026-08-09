from __future__ import annotations

import csv
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .data import stratified_patient_folds
from .experiment_legacy import apply_platt, fit_platt_scaler
from .metrics import (
    average_precision,
    binary_metrics,
    bootstrap_intervals,
    calibration_bins,
    calibration_intercept_slope,
    paired_bootstrap_difference,
    precision_recall_curve_points,
    roc_auc,
    roc_curve_points,
    threshold_at_sensitivity,
)
from .models import (
    PatientBag,
    load_feature_bags,
    load_mil_model,
    predict_mean_pool,
    predict_mil,
    train_mean_pool_fold,
)
from .training import (
    fit_mean_pool_fixed,
    fit_mil_fixed,
    median_epoch,
    predict_mil_resampled,
    select_mil_epoch,
)


MODEL_LABELS = {
    "mean_pool_logistic": "Inception-v3 均值池化 + 逻辑回归",
    "gated_attention_mil": "Inception-v3 + 门控注意力 MIL",
}


def _bags_by_id(bags: list[PatientBag]) -> dict[str, PatientBag]:
    return {bag.patient_id: bag for bag in bags}


def _subset(
    lookup: dict[str, PatientBag], identifiers: list[str]
) -> list[PatientBag]:
    return [lookup[identifier] for identifier in identifiers]


def _inner_split(
    training_ids: list[str],
    lookup: dict[str, PatientBag],
    *,
    outer_fold: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    labels = {identifier: lookup[identifier].label for identifier in training_ids}
    positives = sum(labels.values())
    negatives = len(labels) - positives
    n_splits = min(4, positives, negatives)
    if n_splits < 2:
        raise RuntimeError("Not enough patients for nested inner validation")
    folds = stratified_patient_folds(labels, n_splits, seed + outer_fold)
    return folds[outer_fold % n_splits]


def _write_fold_manifest(
    path: Path,
    train_bags: list[PatientBag],
    fold_by_patient: dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["patient_id", "label", "outer_fold"]
        )
        writer.writeheader()
        for bag in train_bags:
            writer.writerow(
                {
                    "patient_id": bag.patient_id,
                    "label": bag.label,
                    "outer_fold": fold_by_patient[bag.patient_id],
                }
            )


def _write_predictions(
    path: Path,
    *,
    train_bags: list[PatientBag],
    test_bags: list[PatientBag],
    oof_logits: np.ndarray,
    test_logits: np.ndarray,
    oof_probabilities: np.ndarray,
    test_probabilities: np.ndarray,
    fold_by_patient: dict[str, int],
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "patient_id",
        "split",
        "label",
        "outer_fold",
        "logit",
        "probability",
        "threshold",
        "prediction",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for bag, logit, probability in zip(
            train_bags, oof_logits, oof_probabilities
        ):
            writer.writerow(
                {
                    "patient_id": bag.patient_id,
                    "split": "development_oof",
                    "label": bag.label,
                    "outer_fold": fold_by_patient[bag.patient_id],
                    "logit": f"{logit:.10f}",
                    "probability": f"{probability:.10f}",
                    "threshold": f"{threshold:.10f}",
                    "prediction": int(probability >= threshold),
                }
            )
        for bag, logit, probability in zip(
            test_bags, test_logits, test_probabilities
        ):
            writer.writerow(
                {
                    "patient_id": bag.patient_id,
                    "split": "predefined_test",
                    "label": bag.label,
                    "outer_fold": "",
                    "logit": f"{logit:.10f}",
                    "probability": f"{probability:.10f}",
                    "threshold": f"{threshold:.10f}",
                    "prediction": int(probability >= threshold),
                }
            )


def _plot_diagnostics(
    path: Path,
    *,
    model_name: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    fpr, tpr = roc_curve_points(labels, probabilities)
    recall, precision = precision_recall_curve_points(labels, probabilities)
    calibration_x, calibration_y, calibration_n = calibration_bins(
        labels, probabilities, bins=10
    )
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2)
    axes[0].plot([0, 1], [0, 1], "--", color="0.65")
    axes[0].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title=f"ROC (AUROC={roc_auc(labels, probabilities):.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[1].plot(recall, precision, color="#d62728", lw=2)
    axes[1].axhline(float(labels.mean()), ls="--", color="0.65")
    axes[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"PR (AUPRC={average_precision(labels, probabilities):.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[2].plot([0, 1], [0, 1], "--", color="0.65")
    if len(calibration_x):
        sizes = 20 + 100 * calibration_n / calibration_n.max()
        axes[2].scatter(
            calibration_x, calibration_y, s=sizes, color="#2ca02c"
        )
        axes[2].plot(calibration_x, calibration_y, color="#2ca02c")
    axes[2].set(
        xlabel="Mean predicted probability",
        ylabel="Observed MSI-H fraction",
        title="Calibration",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    figure.suptitle(
        f"{MODEL_LABELS[model_name]}：预定义患者级测试集"
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _save_attention_top_tiles(
    path: Path,
    *,
    checkpoint: dict,
    bags: list[PatientBag],
    device: str,
    top_k: int = 20,
) -> None:
    model = load_mil_model(checkpoint, device)
    _, attention = predict_mil(
        model, bags, device=device, return_attention=True
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "patient_id",
                "label",
                "rank",
                "attention",
                "slide_id",
                "tile_path",
            ],
        )
        writer.writeheader()
        for bag in bags:
            weights = attention[bag.patient_id]
            order = np.argsort(-weights)[: min(top_k, len(weights))]
            for rank, index in enumerate(order, start=1):
                writer.writerow(
                    {
                        "patient_id": bag.patient_id,
                        "label": bag.label,
                        "rank": rank,
                        "attention": f"{weights[index]:.12f}",
                        "slide_id": str(bag.slide_ids[index]),
                        "tile_path": str(bag.paths[index]),
                    }
                )


def _serialisable_checkpoint(checkpoint: dict) -> dict:
    return {
        key: value
        for key, value in checkpoint.items()
        if key not in {"state_dict", "feature_mean", "feature_std", "history"}
    }


def _run_one_model(
    *,
    model_name: str,
    train_bags: list[PatientBag],
    test_bags: list[PatientBag],
    folds: list[tuple[list[str], list[str]]],
    output_dir: Path,
    device: str,
    seed: int,
    bootstrap_repetitions: int,
    target_sensitivity: float,
    mil_epochs: int,
    mil_patience: int,
    max_instances: int | None,
    evaluation_repeats: int,
) -> tuple[dict, np.ndarray]:
    lookup = _bags_by_id(train_bags)
    index_by_patient = {
        bag.patient_id: index for index, bag in enumerate(train_bags)
    }
    oof_logits = np.full(len(train_bags), np.nan, dtype=np.float64)
    fold_by_patient: dict[str, int] = {}
    selected_epochs: list[int] = []
    fold_summaries: list[dict] = []
    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    for outer_index, (outer_train_ids, outer_test_ids) in enumerate(folds):
        inner_train_ids, inner_val_ids = _inner_split(
            outer_train_ids,
            lookup,
            outer_fold=outer_index,
            seed=seed + 100,
        )
        inner_train = _subset(lookup, inner_train_ids)
        inner_val = _subset(lookup, inner_val_ids)
        outer_train = _subset(lookup, outer_train_ids)
        outer_test = _subset(lookup, outer_test_ids)

        if model_name == "mean_pool_logistic":
            selector = train_mean_pool_fold(
                inner_train,
                inner_val,
                device=device,
                seed=seed + outer_index,
            )
            epoch = int(selector["best_epoch"])
            checkpoint = fit_mean_pool_fixed(
                outer_train,
                device=device,
                seed=seed + 1_000 + outer_index,
                epochs=epoch,
            )
            outer_logits = predict_mean_pool(
                checkpoint, outer_test, device=device
            )
        elif model_name == "gated_attention_mil":
            selector = select_mil_epoch(
                inner_train,
                inner_val,
                device=device,
                seed=seed + outer_index,
                epochs=mil_epochs,
                patience=mil_patience,
                max_instances=max_instances,
                evaluation_repeats=evaluation_repeats,
            )
            epoch = int(selector["best_epoch"])
            checkpoint = fit_mil_fixed(
                outer_train,
                device=device,
                seed=seed + 1_000 + outer_index,
                epochs=epoch,
                max_instances=max_instances,
            )
            model = load_mil_model(checkpoint, device)
            outer_logits = predict_mil_resampled(
                model,
                outer_test,
                device=device,
                max_instances=max_instances,
                repeats=evaluation_repeats,
                seed=seed + 2_000 + outer_index,
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        selected_epochs.append(epoch)
        for patient_id, logit in zip(outer_test_ids, outer_logits):
            oof_logits[index_by_patient[patient_id]] = float(logit)
            fold_by_patient[patient_id] = outer_index
        torch.save(checkpoint, model_dir / f"outer_fold_{outer_index}.pt")
        fold_summaries.append(
            {
                "outer_fold": outer_index,
                "outer_training_patients": len(outer_train_ids),
                "outer_test_patients": len(outer_test_ids),
                "inner_training_patients": len(inner_train_ids),
                "inner_validation_patients": len(inner_val_ids),
                "selected_epoch": epoch,
                "inner_best_validation_auroc": float(
                    selector["best_validation_auroc"]
                ),
            }
        )
        print(
            f"MODEL={model_name} outer_fold={outer_index + 1}/{len(folds)} "
            f"inner_best_auroc={selector['best_validation_auroc']:.4f} "
            f"selected_epoch={epoch}",
            flush=True,
        )

    if np.any(~np.isfinite(oof_logits)):
        raise RuntimeError(f"{model_name} has missing OOF predictions")

    final_epoch = median_epoch(selected_epochs)
    if model_name == "mean_pool_logistic":
        final_checkpoint = fit_mean_pool_fixed(
            train_bags,
            device=device,
            seed=seed + 9_000,
            epochs=final_epoch,
        )
        test_logits = predict_mean_pool(
            final_checkpoint, test_bags, device=device
        )
    else:
        final_checkpoint = fit_mil_fixed(
            train_bags,
            device=device,
            seed=seed + 9_000,
            epochs=final_epoch,
            max_instances=max_instances,
        )
        final_model = load_mil_model(final_checkpoint, device)
        test_logits = predict_mil_resampled(
            final_model,
            test_bags,
            device=device,
            max_instances=max_instances,
            repeats=evaluation_repeats,
            seed=seed + 10_000,
        )
        _save_attention_top_tiles(
            model_dir / "test_attention_top_tiles_exploratory.csv",
            checkpoint=final_checkpoint,
            bags=test_bags,
            device=device,
        )
    torch.save(final_checkpoint, model_dir / "final_model.pt")

    train_labels = np.asarray([bag.label for bag in train_bags], dtype=np.int64)
    test_labels = np.asarray([bag.label for bag in test_bags], dtype=np.int64)
    slope, intercept = fit_platt_scaler(oof_logits, train_labels)
    oof_probabilities = apply_platt(oof_logits, slope, intercept)
    test_probabilities = apply_platt(test_logits, slope, intercept)
    threshold = threshold_at_sensitivity(
        train_labels,
        oof_probabilities,
        target_sensitivity=target_sensitivity,
    )
    oof_metrics = binary_metrics(
        train_labels, oof_probabilities, threshold
    )
    test_metrics = binary_metrics(
        test_labels, test_probabilities, threshold
    )
    intervals = bootstrap_intervals(
        test_labels,
        test_probabilities,
        threshold,
        repetitions=bootstrap_repetitions,
        seed=seed,
    )
    calibration_intercept, calibration_slope = (
        calibration_intercept_slope(test_labels, test_probabilities)
    )

    _write_predictions(
        model_dir / "patient_predictions.csv",
        train_bags=train_bags,
        test_bags=test_bags,
        oof_logits=oof_logits,
        test_logits=test_logits,
        oof_probabilities=oof_probabilities,
        test_probabilities=test_probabilities,
        fold_by_patient=fold_by_patient,
        threshold=threshold,
    )
    _write_fold_manifest(
        model_dir / "development_outer_folds.csv",
        train_bags,
        fold_by_patient,
    )
    _plot_diagnostics(
        model_dir / "predefined_test_diagnostics.png",
        model_name=model_name,
        labels=test_labels,
        probabilities=test_probabilities,
    )

    result = {
        "model": model_name,
        "role": "primary" if model_name == "gated_attention_mil" else "baseline",
        "cross_fitting": "nested patient-level outer folds; inner validation selects epoch",
        "final_epoch": final_epoch,
        "selected_epochs": selected_epochs,
        "platt_slope_from_development_oof": slope,
        "platt_intercept_from_development_oof": intercept,
        "threshold_from_development_oof": threshold,
        "target_development_sensitivity": target_sensitivity,
        "development_oof_metrics": asdict(oof_metrics),
        "predefined_test_metrics": asdict(test_metrics),
        "predefined_test_95ci": intervals,
        "predefined_test_calibration": {
            "intercept": calibration_intercept,
            "slope": calibration_slope,
        },
        "folds": fold_summaries,
        "final_checkpoint": _serialisable_checkpoint(final_checkpoint),
        "zero_division": 0,
    }
    (model_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return result, test_probabilities


def _environment_snapshot() -> dict:
    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
        }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "gpu": gpu,
    }


def _format_interval(result: dict, name: str) -> str:
    interval = result["predefined_test_95ci"][name]
    return (
        f"{interval['value']:.3f} "
        f"({interval['lower']:.3f}–{interval['upper']:.3f})"
    )


def write_markdown_report(
    path: Path,
    *,
    metadata: dict,
    results: list[dict],
    comparison: dict,
) -> None:
    train = metadata["data"]["train"]
    test = metadata["data"]["test"]
    lines = [
        "# TCGA-CRC-DX 患者级 MSI 预测实验报告",
        "",
        "## 实验定位",
        "",
        "本实验使用 Kather 团队发布的 Zenodo 3832231 固定患者级训练/测试划分，"
        "开展独立再分析与方法扩展。阳性为 MSI-H，阴性为 non-MSI-H（MSS 与 "
        "MSI-L 合并）。这不是 Kather 2019 原始 ResNet18 图块分类器的严格复现。",
        "",
        f"- 开发集：{train['patients']} 例，其中 MSI-H {train['positives']} 例，"
        f"{train['tiles']} 个图块。",
        f"- 预定义测试集：{test['patients']} 例，其中 MSI-H {test['positives']} 例，"
        f"{test['tiles']} 个图块。",
        f"- 开发集：{metadata['n_splits']} 折患者级嵌套交叉拟合；外折只生成一次 "
        "OOF 预测，内折用于选择训练轮数。",
        f"- 决策阈值：仅由开发集 OOF 概率选择，目标灵敏度 "
        f"{100 * metadata['target_sensitivity']:.0f}%，随后原样用于预定义测试集。",
        "- 编码器：冻结的 ImageNet Inception-v3，提取 2048 维图块特征。",
        "- 主模型：门控注意力 MIL；均值池化逻辑回归为预先指定基线。",
        "",
        "## 预定义患者级测试集结果",
        "",
        "| 模型 | AUROC (95% CI) | AUPRC (95% CI) | 灵敏度 (95% CI) | "
        "特异度 (95% CI) | Brier (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {MODEL_LABELS[result['model']]} | "
            f"{_format_interval(result, 'auroc')} | "
            f"{_format_interval(result, 'auprc')} | "
            f"{_format_interval(result, 'sensitivity')} | "
            f"{_format_interval(result, 'specificity')} | "
            f"{_format_interval(result, 'brier')} |"
        )
    lines.extend(["", "### 工作点与校准", ""])
    for result in results:
        metrics = result["predefined_test_metrics"]
        calibration = result["predefined_test_calibration"]
        lines.extend(
            [
                f"- **{MODEL_LABELS[result['model']]}**：阈值 "
                f"{result['threshold_from_development_oof']:.4f}；"
                f"TP/FP/TN/FN = {metrics['tp']}/{metrics['fp']}/"
                f"{metrics['tn']}/{metrics['fn']}；PPV {metrics['ppv']:.3f}，"
                f"NPV {metrics['npv']:.3f}；测试集校准截距 "
                f"{calibration['intercept']:.3f}、斜率 "
                f"{calibration['slope']:.3f}。"
            ]
        )
    lines.extend(
        [
            "",
            "### 配对模型比较",
            "",
            "差值定义为“门控注意力 MIL − 均值池化基线”，并在相同测试患者上"
            "进行分层配对 bootstrap：",
            "",
            f"- AUROC 差值 {comparison['auroc']['value']:.3f} "
            f"(95% CI {comparison['auroc']['lower']:.3f}–"
            f"{comparison['auroc']['upper']:.3f})。",
            f"- AUPRC 差值 {comparison['auprc']['value']:.3f} "
            f"(95% CI {comparison['auprc']['lower']:.3f}–"
            f"{comparison['auprc']['upper']:.3f})。",
            "",
            "## 数据与统计说明",
            "",
            "- 数据集 DOI：10.5281/zenodo.3832231，许可 CC BY 4.0。",
            "- 图块来自人工圈定肿瘤区，512×512 px、0.5 µm/px，并已由发布者进行 "
            "Macenko 标准化。训练图块被发布者欠采样平衡，测试图块未平衡。",
            "- 图块继承患者标签，属于弱监督标签；所有划分、损失与统计评价均以"
            "患者为单位。",
            "- 置信区间为患者级分层 percentile bootstrap，只反映当前测试患者"
            "抽样不确定性，不包含重复训练造成的模型不确定性。",
            "- AUPRC、PPV 与 NPV 依赖当前测试集 MSI-H 患病率。零分母指标按"
            "`zero_division=0` 处理。",
            "",
            "## 解释边界",
            "",
            "结果仅适用于人工圈定并颜色标准化的公开 TCGA 肿瘤图块，不能视为"
            "原始 WSI 自动流程、跨中心域泛化或本院外部临床验证。模型不能替代 "
            "MMR-IHC、MSI-PCR 或 NGS。注意力最高图块仅用于探索性质控，不能"
            "解释为经病理学验证的病灶边界、因果机制或免疫治疗反应证据。",
            "",
            "## 主要参考",
            "",
            "- Kather JN, et al. *Nature Medicine*. 2019. "
            "doi:10.1038/s41591-019-0462-y.",
            "- Ilse M, et al. Attention-based Deep Multiple Instance Learning. "
            "ICML 2018.",
            "- Macenko M, et al. ISBI 2009. "
            "doi:10.1109/ISBI.2009.5193250.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_experiment(
    *,
    feature_dir: Path,
    output_dir: Path,
    device: str = "cuda",
    n_splits: int = 5,
    seed: int = 20260725,
    bootstrap_repetitions: int = 2000,
    target_sensitivity: float = 0.95,
    mil_epochs: int = 50,
    mil_patience: int = 8,
    max_instances: int | None = 512,
    evaluation_repeats: int = 5,
) -> dict:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_bags = load_feature_bags(feature_dir, "train")
    test_bags = load_feature_bags(feature_dir, "test")
    train_ids = {bag.patient_id for bag in train_bags}
    test_ids = {bag.patient_id for bag in test_bags}
    overlap = train_ids.intersection(test_ids)
    if overlap:
        raise RuntimeError(
            f"Patient leakage between train and test: {sorted(overlap)[:10]}"
        )
    train_labels = {bag.patient_id: bag.label for bag in train_bags}
    folds = stratified_patient_folds(train_labels, n_splits, seed)

    def data_summary(bags: list[PatientBag]) -> dict:
        counts = [len(bag.features) for bag in bags]
        return {
            "patients": len(bags),
            "positives": int(sum(bag.label for bag in bags)),
            "tiles": int(sum(counts)),
            "patients_below_10_tiles": int(sum(count < 10 for count in counts)),
            "tiles_per_patient_min": int(min(counts)),
            "tiles_per_patient_median": float(np.median(counts)),
            "tiles_per_patient_max": int(max(counts)),
        }

    encoder_metadata = None
    encoder_path = feature_dir / "encoder_metadata.json"
    if encoder_path.exists():
        encoder_metadata = json.loads(encoder_path.read_text(encoding="utf-8"))
    metadata = {
        "started_at_unix": time.time(),
        "feature_dir": str(feature_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "device": device,
        "seed": seed,
        "n_splits": n_splits,
        "bootstrap_repetitions": bootstrap_repetitions,
        "target_sensitivity": target_sensitivity,
        "mil_epochs": mil_epochs,
        "mil_patience": mil_patience,
        "max_instances": max_instances,
        "evaluation_repeats": evaluation_repeats,
        "environment": _environment_snapshot(),
        "encoder_metadata": encoder_metadata,
        "source_dataset": {
            "name": "TCGA-CRC-DX color-normalized tumor tiles",
            "doi": "10.5281/zenodo.3832231",
            "license": "CC BY 4.0",
            "train_zip_md5": "b93b040fb6057b91f0524dd71a73273e",
            "test_zip_md5": "cf2f738a256da1a9353decb79663ebba",
            "positive_label": "MSI-H",
            "negative_label": "non-MSI-H (MSS + MSI-L)",
        },
        "data": {
            "train": data_summary(train_bags),
            "test": data_summary(test_bags),
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    results: list[dict] = []
    probabilities: dict[str, np.ndarray] = {}
    for model_name in ("mean_pool_logistic", "gated_attention_mil"):
        result, test_probability = _run_one_model(
            model_name=model_name,
            train_bags=train_bags,
            test_bags=test_bags,
            folds=folds,
            output_dir=output_dir,
            device=device,
            seed=seed,
            bootstrap_repetitions=bootstrap_repetitions,
            target_sensitivity=target_sensitivity,
            mil_epochs=mil_epochs,
            mil_patience=mil_patience,
            max_instances=max_instances,
            evaluation_repeats=evaluation_repeats,
        )
        results.append(result)
        probabilities[model_name] = test_probability

    test_label_array = np.asarray(
        [bag.label for bag in test_bags], dtype=np.int64
    )
    comparison = {
        metric: paired_bootstrap_difference(
            test_label_array,
            probabilities["gated_attention_mil"],
            probabilities["mean_pool_logistic"],
            metric=metric,
            repetitions=bootstrap_repetitions,
            seed=seed + offset,
        )
        for metric, offset in (("auroc", 31), ("auprc", 47))
    }
    (output_dir / "paired_model_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata["completed_at_unix"] = time.time()
    metadata["elapsed_seconds"] = (
        metadata["completed_at_unix"] - metadata["started_at_unix"]
    )
    metadata["results"] = results
    metadata["paired_model_comparison"] = comparison
    (output_dir / "experiment_results.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    write_markdown_report(
        output_dir / "REPORT.md",
        metadata=metadata,
        results=results,
        comparison=comparison,
    )
    return metadata
