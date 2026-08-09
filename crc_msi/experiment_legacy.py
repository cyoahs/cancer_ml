from __future__ import annotations

import csv
import json
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.nn import functional as F

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .data import stratified_patient_folds
from .metrics import (
    average_precision,
    binary_metrics,
    bootstrap_intervals,
    calibration_bins,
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
    train_mil_fold,
)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    return value


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40, 40)))


def fit_platt_scaler(
    logits: np.ndarray, labels: np.ndarray
) -> tuple[float, float]:
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    slope = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    intercept = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [slope, intercept],
        lr=0.5,
        max_iter=200,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        calibrated_logits = slope * x + intercept
        loss = F.binary_cross_entropy_with_logits(calibrated_logits, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(slope.detach().item()), float(intercept.detach().item())


def apply_platt(
    logits: np.ndarray, slope: float, intercept: float
) -> np.ndarray:
    return sigmoid(slope * np.asarray(logits) + intercept)


def _bags_by_id(bags: list[PatientBag]) -> dict[str, PatientBag]:
    return {bag.patient_id: bag for bag in bags}


def _subset(
    bags_by_id: dict[str, PatientBag], identifiers: list[str]
) -> list[PatientBag]:
    return [bags_by_id[identifier] for identifier in identifiers]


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
        "fold",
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
                    "split": "train_oof",
                    "label": bag.label,
                    "fold": fold_by_patient[bag.patient_id],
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
                    "split": "locked_test",
                    "label": bag.label,
                    "fold": "",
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
    auc = roc_auc(labels, probabilities)
    ap = average_precision(labels, probabilities)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2)
    axes[0].plot([0, 1], [0, 1], "--", color="0.65")
    axes[0].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title=f"ROC (AUROC={auc:.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[1].plot(recall, precision, color="#d62728", lw=2)
    axes[1].axhline(
        float(labels.mean()), ls="--", color="0.65", label="prevalence"
    )
    axes[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"Precision–recall (AUPRC={ap:.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[2].plot([0, 1], [0, 1], "--", color="0.65")
    if len(calibration_x):
        sizes = 20 + 100 * calibration_n / calibration_n.max()
        axes[2].scatter(
            calibration_x,
            calibration_y,
            s=sizes,
            color="#2ca02c",
            alpha=0.85,
        )
        axes[2].plot(calibration_x, calibration_y, color="#2ca02c")
    axes[2].set(
        xlabel="Mean predicted probability",
        ylabel="Observed MSI-H fraction",
        title="Calibration",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    figure.suptitle(f"{model_name}: locked patient-level test set")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _serialisable_checkpoint_metadata(checkpoint: dict) -> dict:
    return {
        key: value
        for key, value in checkpoint.items()
        if key not in {"state_dict", "feature_mean", "feature_std"}
    }


def _save_attention_top_tiles(
    *,
    path: Path,
    checkpoints: list[dict],
    bags: list[PatientBag],
    device: str,
    top_k: int = 20,
) -> None:
    attention_by_fold: list[dict[str, np.ndarray]] = []
    for checkpoint in checkpoints:
        model = load_mil_model(checkpoint, device)
        _, attention = predict_mil(
            model, bags, device=device, return_attention=True
        )
        attention_by_fold.append(attention)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "patient_id",
            "label",
            "rank",
            "attention",
            "slide_id",
            "tile_path",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for bag in bags:
            averaged = np.mean(
                [
                    fold_attention[bag.patient_id]
                    for fold_attention in attention_by_fold
                ],
                axis=0,
            )
            order = np.argsort(-averaged)[: min(top_k, len(averaged))]
            for rank, index in enumerate(order, start=1):
                writer.writerow(
                    {
                        "patient_id": bag.patient_id,
                        "label": bag.label,
                        "rank": rank,
                        "attention": f"{averaged[index]:.12f}",
                        "slide_id": str(bag.slide_ids[index]),
                        "tile_path": str(bag.paths[index]),
                    }
                )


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
) -> dict:
    train_lookup = _bags_by_id(train_bags)
    patient_to_index = {
        bag.patient_id: index for index, bag in enumerate(train_bags)
    }
    oof_logits = np.full(len(train_bags), np.nan, dtype=np.float64)
    test_fold_logits: list[np.ndarray] = []
    fold_by_patient: dict[str, int] = {}
    checkpoints: list[dict] = []
    fold_summaries: list[dict] = []

    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    for fold_index, (training_ids, validation_ids) in enumerate(folds):
        training = _subset(train_lookup, training_ids)
        validation = _subset(train_lookup, validation_ids)
        if model_name == "mean_pool_logistic":
            checkpoint = train_mean_pool_fold(
                training,
                validation,
                device=device,
                seed=seed + fold_index,
            )
            validation_logits = predict_mean_pool(
                checkpoint, validation, device=device
            )
            test_logits = predict_mean_pool(
                checkpoint, test_bags, device=device
            )
        elif model_name == "gated_attention_mil":
            checkpoint = train_mil_fold(
                training,
                validation,
                device=device,
                seed=seed + fold_index,
                epochs=mil_epochs,
                patience=mil_patience,
                max_instances=max_instances,
            )
            model = load_mil_model(checkpoint, device)
            validation_logits, _ = predict_mil(
                model, validation, device=device
            )
            test_logits, _ = predict_mil(
                model, test_bags, device=device
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        for patient_id, logit in zip(validation_ids, validation_logits):
            oof_logits[patient_to_index[patient_id]] = float(logit)
            fold_by_patient[patient_id] = fold_index
        test_fold_logits.append(test_logits)
        checkpoints.append(checkpoint)
        checkpoint_path = model_dir / f"fold_{fold_index}.pt"
        torch.save(checkpoint, checkpoint_path)
        fold_summary = {
            "fold": fold_index,
            "training_patients": len(training),
            "validation_patients": len(validation),
            **_serialisable_checkpoint_metadata(checkpoint),
        }
        fold_summaries.append(fold_summary)
        print(
            f"MODEL={model_name} fold={fold_index + 1}/{len(folds)} "
            f"best_val_auroc={checkpoint['best_validation_auroc']:.4f} "
            f"best_epoch={checkpoint['best_epoch']}",
            flush=True,
        )

    if np.any(~np.isfinite(oof_logits)):
        raise RuntimeError(f"{model_name} has missing OOF predictions")
    test_logits = np.mean(np.stack(test_fold_logits, axis=0), axis=0)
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
    test_intervals = bootstrap_intervals(
        test_labels,
        test_probabilities,
        threshold,
        repetitions=bootstrap_repetitions,
        seed=seed,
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
    _plot_diagnostics(
        model_dir / "locked_test_diagnostics.png",
        model_name=model_name,
        labels=test_labels,
        probabilities=test_probabilities,
    )
    if model_name == "gated_attention_mil":
        _save_attention_top_tiles(
            path=model_dir / "locked_test_attention_top_tiles.csv",
            checkpoints=checkpoints,
            bags=test_bags,
            device=device,
        )

    result = {
        "model": model_name,
        "platt_slope": slope,
        "platt_intercept": intercept,
        "threshold_from_oof": threshold,
        "target_oof_sensitivity": target_sensitivity,
        "oof_metrics": asdict(oof_metrics),
        "locked_test_metrics": asdict(test_metrics),
        "locked_test_95ci": test_intervals,
        "folds": fold_summaries,
    }
    (model_dir / "results.json").write_text(
        json.dumps(_json_safe(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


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
    interval = result["locked_test_95ci"][name]
    return (
        f"{interval['value']:.3f} "
        f"({interval['lower']:.3f}–{interval['upper']:.3f})"
    )


def write_markdown_report(
    path: Path,
    *,
    metadata: dict,
    results: list[dict],
) -> None:
    train = metadata["data"]["train"]
    test = metadata["data"]["test"]
    lines = [
        "# TCGA-CRC-DX 患者级 MSI 预测实验报告",
        "",
        "## 数据与任务",
        "",
        "主任务为从结直肠癌 H&E 肿瘤区图块预测患者级 "
        "MSI-H（阳性）与 non-MSI-H（MSS/MSI-L，阴性）。"
        "所有划分、校准、阈值选择和指标均以患者为单位。",
        "",
        f"- 开发集：{train['patients']} 例，其中 MSI-H "
        f"{train['positives']} 例；{train['tiles']} 个图块。",
        f"- 锁定测试集：{test['patients']} 例，其中 MSI-H "
        f"{test['positives']} 例；{test['tiles']} 个图块。",
        f"- 开发集采用 {metadata['n_splits']} 折患者级分层交叉验证；"
        "锁定测试集不参与调参、校准或阈值选择。",
        "- 图像编码器：ImageNet 预训练 Inception V3，冻结提取 "
        "2048 维图块特征；主模型为 gated-attention MIL。",
        "",
        "## 锁定测试集结果",
        "",
        "| 模型 | AUROC (95% CI) | AUPRC (95% CI) | 灵敏度 (95% CI) | "
        "特异度 (95% CI) | Brier (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "mean_pool_logistic": "均值池化 + 逻辑回归",
        "gated_attention_mil": "门控注意力 MIL",
    }
    for result in results:
        lines.append(
            f"| {labels.get(result['model'], result['model'])} | "
            f"{_format_interval(result, 'auroc')} | "
            f"{_format_interval(result, 'auprc')} | "
            f"{_format_interval(result, 'sensitivity')} | "
            f"{_format_interval(result, 'specificity')} | "
            f"{_format_interval(result, 'brier')} |"
        )
    lines.extend(
        [
            "",
            "阈值在开发集 out-of-fold 预测上预先选定，以达到目标灵敏度，"
            "随后原样应用于锁定测试集。置信区间采用患者级分层 bootstrap。",
            "",
            "## 解释边界",
            "",
            "本实验验证的是公开 TCGA 图块上的 MSI 预测，不等同于本院外部"
            "临床验证。公开图块已由原作者圈定肿瘤区并完成 Macenko 标准化；"
            "因此结果不能外推为从原始 WSI 到临床决策的全自动性能。肿瘤微环境、"
            "治疗反应和生存结局需要独立标签与独立实验，未由 MSI 概率直接推导。",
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
    seed: int = 2025,
    bootstrap_repetitions: int = 2000,
    target_sensitivity: float = 0.90,
    mil_epochs: int = 50,
    mil_patience: int = 8,
    max_instances: int | None = 512,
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
        "environment": _environment_snapshot(),
        "data": {
            "train": {
                "patients": len(train_bags),
                "positives": int(sum(bag.label for bag in train_bags)),
                "tiles": int(sum(len(bag.features) for bag in train_bags)),
            },
            "test": {
                "patients": len(test_bags),
                "positives": int(sum(bag.label for bag in test_bags)),
                "tiles": int(sum(len(bag.features) for bag in test_bags)),
            },
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    results: list[dict] = []
    for model_name in ("mean_pool_logistic", "gated_attention_mil"):
        results.append(
            _run_one_model(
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
            )
        )
    metadata["completed_at_unix"] = time.time()
    metadata["elapsed_seconds"] = (
        metadata["completed_at_unix"] - metadata["started_at_unix"]
    )
    metadata["results"] = results
    (output_dir / "experiment_results.json").write_text(
        json.dumps(_json_safe(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown_report(
        output_dir / "REPORT.md", metadata=metadata, results=results
    )
    return metadata
