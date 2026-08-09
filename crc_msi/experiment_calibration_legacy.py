from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import stratified_patient_folds
from .experiment_legacy import apply_platt, fit_platt_scaler
from .experiment_nested_legacy import (
    MODEL_LABELS,
    _bags_by_id,
    _environment_snapshot,
    _inner_split,
    _plot_diagnostics,
    _save_attention_top_tiles,
    _serialisable_checkpoint,
    _subset,
    _write_fold_manifest,
)
from .metrics_protocol import (
    binary_metrics,
    bootstrap_intervals,
    calibration_intercept_slope,
    paired_bootstrap_difference,
    threshold_at_sensitivity,
)
from .models import (
    PatientBag,
    load_feature_bags,
    load_mil_model,
    predict_mean_pool,
    train_mean_pool_fold,
)
from .training import (
    fit_mean_pool_fixed,
    fit_mil_fixed,
    median_epoch,
    predict_mil_resampled,
    select_mil_epoch,
)


def stratified_calibration_split(
    bags: list[PatientBag],
    *,
    fraction: float = 0.20,
    seed: int = 20260725,
) -> tuple[list[PatientBag], list[PatientBag]]:
    """Return disjoint modeling and fixed calibration patient subsets."""
    if not 0 < fraction < 0.5:
        raise ValueError("calibration fraction must be in (0, 0.5)")
    rng = np.random.default_rng(seed)
    modeling: list[PatientBag] = []
    calibration: list[PatientBag] = []
    for label in (0, 1):
        class_bags = [bag for bag in bags if bag.label == label]
        if len(class_bags) < 5:
            raise RuntimeError(
                "At least five patients per class are required for an "
                "independent calibration holdout"
            )
        order = rng.permutation(len(class_bags))
        calibration_count = max(2, int(round(len(class_bags) * fraction)))
        calibration_count = min(calibration_count, len(class_bags) - 3)
        held_out = set(order[:calibration_count].tolist())
        for index, bag in enumerate(class_bags):
            (calibration if index in held_out else modeling).append(bag)
    modeling.sort(key=lambda bag: bag.patient_id)
    calibration.sort(key=lambda bag: bag.patient_id)
    return modeling, calibration


def calibrate_final_logits(
    calibration_logits: np.ndarray,
    calibration_labels: np.ndarray,
    test_logits: np.ndarray,
    *,
    target_sensitivity: float,
) -> dict:
    """Fit one calibration transform and apply it unchanged to both scales."""
    slope, intercept = fit_platt_scaler(
        np.asarray(calibration_logits), np.asarray(calibration_labels)
    )
    calibration_probabilities = apply_platt(
        calibration_logits, slope, intercept
    )
    test_probabilities = apply_platt(test_logits, slope, intercept)
    threshold = threshold_at_sensitivity(
        calibration_labels,
        calibration_probabilities,
        target_sensitivity=target_sensitivity,
    )
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "threshold": float(threshold),
        "calibration_probabilities": calibration_probabilities,
        "test_probabilities": test_probabilities,
    }


def _write_development_split(
    path: Path,
    modeling_bags: list[PatientBag],
    calibration_bags: list[PatientBag],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["patient_id", "label", "role"]
        )
        writer.writeheader()
        for role, bags in (
            ("modeling", modeling_bags),
            ("calibration_holdout", calibration_bags),
        ):
            for bag in bags:
                writer.writerow(
                    {
                        "patient_id": bag.patient_id,
                        "label": bag.label,
                        "role": role,
                    }
                )


def _write_predictions(
    path: Path,
    *,
    modeling_bags: list[PatientBag],
    calibration_bags: list[PatientBag],
    test_bags: list[PatientBag],
    oof_logits: np.ndarray,
    calibration_logits: np.ndarray,
    test_logits: np.ndarray,
    calibration_probabilities: np.ndarray,
    test_probabilities: np.ndarray,
    fold_by_patient: dict[str, int],
    threshold: float,
) -> None:
    fields = [
        "patient_id", "split", "label", "outer_fold", "logit",
        "probability", "probability_role", "threshold", "prediction",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        oof_probabilities = apply_platt(oof_logits, 1.0, 0.0)
        groups = (
            (
                modeling_bags, oof_logits, oof_probabilities,
                "modeling_oof", "uncalibrated_sigmoid",
            ),
            (
                calibration_bags, calibration_logits,
                calibration_probabilities, "calibration_holdout",
                "platt_calibrated",
            ),
            (
                test_bags, test_logits, test_probabilities,
                "predefined_test", "platt_calibrated",
            ),
        )
        for bags, logits, probabilities, split, role in groups:
            for bag, logit, probability in zip(bags, logits, probabilities):
                is_modeling = split == "modeling_oof"
                writer.writerow(
                    {
                        "patient_id": bag.patient_id,
                        "split": split,
                        "label": bag.label,
                        "outer_fold": (
                            fold_by_patient[bag.patient_id]
                            if is_modeling else ""
                        ),
                        "logit": f"{logit:.10f}",
                        "probability": f"{probability:.10f}",
                        "probability_role": role,
                        "threshold": "" if is_modeling else f"{threshold:.10f}",
                        "prediction": (
                            "" if is_modeling
                            else int(probability >= threshold)
                        ),
                    }
                )


def _run_one_model(
    *,
    model_name: str,
    modeling_bags: list[PatientBag],
    calibration_bags: list[PatientBag],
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
    lookup = _bags_by_id(modeling_bags)
    index_by_patient = {
        bag.patient_id: index for index, bag in enumerate(modeling_bags)
    }
    oof_logits = np.full(len(modeling_bags), np.nan, dtype=np.float64)
    fold_by_patient: dict[str, int] = {}
    selected_epochs: list[int] = []
    fold_summaries: list[dict] = []
    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    for outer_index, (outer_train_ids, outer_test_ids) in enumerate(folds):
        inner_train_ids, inner_val_ids = _inner_split(
            outer_train_ids, lookup, outer_fold=outer_index, seed=seed + 100
        )
        inner_train = _subset(lookup, inner_train_ids)
        inner_val = _subset(lookup, inner_val_ids)
        outer_train = _subset(lookup, outer_train_ids)
        outer_test = _subset(lookup, outer_test_ids)
        if model_name == "mean_pool_logistic":
            selector = train_mean_pool_fold(
                inner_train, inner_val, device=device, seed=seed + outer_index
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
        else:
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
            outer_logits = predict_mil_resampled(
                load_mil_model(checkpoint, device),
                outer_test,
                device=device,
                max_instances=max_instances,
                repeats=evaluation_repeats,
                seed=seed + 2_000 + outer_index,
            )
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
            f"selected_epoch={epoch}", flush=True
        )
    if np.any(~np.isfinite(oof_logits)):
        raise RuntimeError(f"{model_name} has missing modeling OOF predictions")

    final_epoch = median_epoch(selected_epochs)
    if model_name == "mean_pool_logistic":
        final_checkpoint = fit_mean_pool_fixed(
            modeling_bags,
            device=device,
            seed=seed + 9_000,
            epochs=final_epoch,
        )
        final_logits = predict_mean_pool(
            final_checkpoint, calibration_bags + test_bags, device=device
        )
    else:
        final_checkpoint = fit_mil_fixed(
            modeling_bags,
            device=device,
            seed=seed + 9_000,
            epochs=final_epoch,
            max_instances=max_instances,
        )
        final_logits = predict_mil_resampled(
            load_mil_model(final_checkpoint, device),
            calibration_bags + test_bags,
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

    n_calibration = len(calibration_bags)
    calibration_logits = np.asarray(
        final_logits[:n_calibration], dtype=np.float64
    )
    test_logits = np.asarray(final_logits[n_calibration:], dtype=np.float64)
    modeling_labels = np.asarray(
        [bag.label for bag in modeling_bags], dtype=np.int64
    )
    calibration_labels = np.asarray(
        [bag.label for bag in calibration_bags], dtype=np.int64
    )
    test_labels = np.asarray([bag.label for bag in test_bags], dtype=np.int64)
    calibrated = calibrate_final_logits(
        calibration_logits,
        calibration_labels,
        test_logits,
        target_sensitivity=target_sensitivity,
    )
    threshold = calibrated["threshold"]
    calibration_probabilities = calibrated["calibration_probabilities"]
    test_probabilities = calibrated["test_probabilities"]
    modeling_metrics = binary_metrics(
        modeling_labels, apply_platt(oof_logits, 1.0, 0.0), 0.5
    )
    calibration_metrics = binary_metrics(
        calibration_labels, calibration_probabilities, threshold
    )
    test_metrics = binary_metrics(test_labels, test_probabilities, threshold)
    intervals = bootstrap_intervals(
        test_labels,
        test_probabilities,
        threshold,
        repetitions=bootstrap_repetitions,
        seed=seed,
    )
    assessment = calibration_intercept_slope(
        test_labels, test_probabilities
    )
    _write_predictions(
        model_dir / "patient_predictions.csv",
        modeling_bags=modeling_bags,
        calibration_bags=calibration_bags,
        test_bags=test_bags,
        oof_logits=oof_logits,
        calibration_logits=calibration_logits,
        test_logits=test_logits,
        calibration_probabilities=calibration_probabilities,
        test_probabilities=test_probabilities,
        fold_by_patient=fold_by_patient,
        threshold=threshold,
    )
    _write_fold_manifest(
        model_dir / "modeling_outer_folds.csv",
        modeling_bags,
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
        "protocol": (
            "fixed stratified calibration holdout; nested CV and final fitting "
            "restricted to modeling patients"
        ),
        "final_epoch": final_epoch,
        "selected_epochs": selected_epochs,
        "platt_slope_from_calibration_holdout": calibrated["slope"],
        "platt_intercept_from_calibration_holdout": calibrated["intercept"],
        "threshold_from_calibration_holdout": threshold,
        "target_calibration_sensitivity": target_sensitivity,
        "modeling_oof_metrics_at_0_5": asdict(modeling_metrics),
        "calibration_holdout_metrics": asdict(calibration_metrics),
        "predefined_test_metrics": asdict(test_metrics),
        "predefined_test_95ci": intervals,
        "predefined_test_calibration": assessment,
        "folds": fold_summaries,
        "final_checkpoint": _serialisable_checkpoint(final_checkpoint),
        "zero_division": 0,
    }
    (model_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return result, test_probabilities


def _summary(bags: list[PatientBag]) -> dict:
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


def write_markdown_report(
    path: Path, *, metadata: dict, results: list[dict], comparison: dict
) -> None:
    modeling = metadata["data"]["modeling"]
    calibration = metadata["data"]["calibration_holdout"]
    test = metadata["data"]["test"]
    lines = [
        "# TCGA-CRC-DX 患者级 MSI 预测实验报告",
        "",
        "## 严格隔离的实验协议",
        "",
        f"- 原 TRAIN 先固定划分为建模集 {modeling['patients']} 例和独立校准集 "
        f"{calibration['patients']} 例；校准患者不参与交叉验证、轮数选择或最终拟合。",
        f"- 建模集执行 {metadata['n_splits']} 折患者级嵌套交叉验证；OOF 只报告"
        "建模性能。",
        "- 最终模型仅在完整建模集拟合，并由同一个模型预测校准集和预定义 "
        f"TEST（{test['patients']} 例）。",
        f"- Platt 参数及目标灵敏度 {100*metadata['target_sensitivity']:.0f}% "
        "工作点仅在校准集确定，随后不作改动地应用于 TEST。",
        "",
        "## 预定义测试集结果",
        "",
        "| 模型 | AUROC | AUPRC | 灵敏度 | 特异度 | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result["predefined_test_metrics"]
        lines.append(
            f"| {MODEL_LABELS[result['model']]} | {metrics['auroc']:.3f} | "
            f"{metrics['auprc']:.3f} | {metrics['sensitivity']:.3f} | "
            f"{metrics['specificity']:.3f} | {metrics['brier']:.3f} |"
        )
    lines.extend(["", "## 工作点与测试集校准评估", ""])
    for result in results:
        assessment = result["predefined_test_calibration"]
        if assessment["status"] == "ok":
            calibration_text = (
                f"截距 {assessment['intercept']:.3f}、"
                f"斜率 {assessment['slope']:.3f}"
            )
        else:
            calibration_text = f"不可估（{assessment['reason']}）"
        lines.append(
            f"- **{MODEL_LABELS[result['model']]}**：校准集阈值 "
            f"{result['threshold_from_calibration_holdout']:.4f}；"
            f"TEST 校准 {calibration_text}。"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "这是公开 TCGA 人工圈定、颜色标准化肿瘤图块上的预定义内部测试，"
            "不是跨中心临床外部验证，不能替代 MMR-IHC、MSI-PCR 或 NGS。",
            "",
            "标签为 MSI-H 对 non-MSI-H（MSS 与 MSI-L 合并）。数据集 DOI："
            "10.5281/zenodo.3832231。",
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
    calibration_fraction: float = 0.20,
) -> dict:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    output_dir.mkdir(parents=True, exist_ok=True)
    original_train = load_feature_bags(feature_dir, "train")
    test_bags = load_feature_bags(feature_dir, "test")
    if {b.patient_id for b in original_train} & {
        b.patient_id for b in test_bags
    }:
        raise RuntimeError("Patient leakage between TRAIN and TEST")
    modeling_bags, calibration_bags = stratified_calibration_split(
        original_train, fraction=calibration_fraction, seed=seed
    )
    folds = stratified_patient_folds(
        {bag.patient_id: bag.label for bag in modeling_bags}, n_splits, seed
    )
    _write_development_split(
        output_dir / "development_split.csv",
        modeling_bags,
        calibration_bags,
    )
    metadata = {
        "started_at_unix": time.time(),
        "feature_dir": str(feature_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "device": device,
        "seed": seed,
        "n_splits": n_splits,
        "bootstrap_repetitions": bootstrap_repetitions,
        "target_sensitivity": target_sensitivity,
        "calibration_fraction": calibration_fraction,
        "protocol": {
            "modeling": "nested CV, epoch selection, final model fitting",
            "calibration_holdout": "Platt fitting and threshold selection only",
            "test": "locked final evaluation only",
        },
        "mil_epochs": mil_epochs,
        "mil_patience": mil_patience,
        "max_instances": max_instances,
        "evaluation_repeats": evaluation_repeats,
        "environment": _environment_snapshot(),
        "data": {
            "original_train": _summary(original_train),
            "modeling": _summary(modeling_bags),
            "calibration_holdout": _summary(calibration_bags),
            "test": _summary(test_bags),
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    results: list[dict] = []
    probabilities: dict[str, np.ndarray] = {}
    for model_name in ("mean_pool_logistic", "gated_attention_mil"):
        result, test_probability = _run_one_model(
            model_name=model_name,
            modeling_bags=modeling_bags,
            calibration_bags=calibration_bags,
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
    test_labels = np.asarray([bag.label for bag in test_bags], dtype=np.int64)
    comparison = {
        metric: paired_bootstrap_difference(
            test_labels,
            probabilities["gated_attention_mil"],
            probabilities["mean_pool_logistic"],
            metric=metric,
            repetitions=bootstrap_repetitions,
            seed=seed + offset,
        )
        for metric, offset in (("auroc", 31), ("auprc", 47))
    }
    metadata["completed_at_unix"] = time.time()
    metadata["elapsed_seconds"] = (
        metadata["completed_at_unix"] - metadata["started_at_unix"]
    )
    metadata["results"] = results
    metadata["paired_model_comparison"] = comparison
    (output_dir / "paired_model_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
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
