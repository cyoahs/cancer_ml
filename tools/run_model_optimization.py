from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.nn import functional as F

from crc_msi.data import stratified_patient_folds
from crc_msi.experiment_calibration_legacy import (
    _summary,
    _write_development_split,
    _write_predictions,
    stratified_calibration_split,
)
from crc_msi.experiment_legacy import apply_platt
from crc_msi.experiment_nested_legacy import (
    _environment_snapshot,
    _plot_diagnostics,
    _serialisable_checkpoint,
    _write_fold_manifest,
)
from crc_msi.experiment_stable_legacy import _stable_platt_fit
from crc_msi.metrics_protocol import (
    average_precision,
    binary_metrics,
    bootstrap_intervals,
    calibration_intercept_slope,
    paired_bootstrap_difference,
    roc_auc,
    threshold_at_sensitivity,
)
from crc_msi.models import (
    GatedAttentionMIL,
    MeanPoolLogistic,
    PatientBag,
    load_feature_bags,
    load_mil_model,
    patient_mean_features,
    predict_mean_pool,
    set_reproducible_seed,
)
from crc_msi.training import (
    _sample_features,
    _stable_patient_seed,
    predict_mil_resampled,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "data" / "features" / "inception_v3"
DEFAULT_OUTPUT = ROOT / "artifacts" / "tcga_crc_msi_optimized"
LEGACY_RESULTS = ROOT / "artifacts" / "tcga_crc_msi"
MODEL_NAMES = ("mean_pool_logistic", "gated_attention_mil")


@dataclass(frozen=True)
class MeanConfig:
    learning_rate: float
    weight_decay: float
    positive_weight_power: float
    epochs: int


@dataclass(frozen=True)
class MilConfig:
    hidden_dim: int
    attention_dim: int
    dropout: float
    learning_rate: float
    weight_decay: float
    positive_weight_power: float
    patient_batch_size: int
    max_instances: int
    epochs: int
    evaluation_repeats: int = 5


Config = MeanConfig | MilConfig


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def state_dict_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def make_positive_weight(
    bags: list[PatientBag],
    power: float,
    device: str,
) -> torch.Tensor:
    labels = np.asarray([bag.label for bag in bags], dtype=np.int64)
    positives = max(int(labels.sum()), 1)
    negatives = max(int((labels == 0).sum()), 1)
    return torch.tensor(
        (negatives / positives) ** power,
        dtype=torch.float32,
        device=device,
    )


def fit_mean(
    bags: list[PatientBag],
    config: MeanConfig,
    *,
    device: str,
    seed: int,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    features = patient_mean_features(bags)
    feature_mean = features.mean(dim=0)
    feature_std = features.std(dim=0).clamp_min(1e-6)
    features = ((features - feature_mean) / feature_std).to(device)
    labels = torch.tensor(
        [bag.label for bag in bags],
        dtype=torch.float32,
        device=device,
    )
    model = MeanPoolLogistic(int(features.shape[1])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    pos_weight = make_positive_weight(
        bags,
        config.positive_weight_power,
        device,
    )
    history: list[dict[str, float | int]] = []
    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=pos_weight,
        )
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch + 1, "loss": float(loss.item())})
    return {
        "state_dict": state_dict_cpu(model),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "input_dim": int(features.shape[1]),
        "best_epoch": config.epochs,
        "history": history,
        "training_mode": "fixed_hyperparameter_refit",
        "optimization_config": asdict(config),
    }


def fit_mil(
    bags: list[PatientBag],
    config: MilConfig,
    *,
    device: str,
    seed: int,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    input_dim = int(bags[0].features.shape[1])
    model = GatedAttentionMIL(
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        attention_dim=config.attention_dim,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    pos_weight = make_positive_weight(
        bags,
        config.positive_weight_power,
        device,
    )
    history: list[dict[str, float | int]] = []
    for epoch in range(config.epochs):
        model.train()
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(bags))
        losses: list[float] = []
        for start in range(0, len(order), config.patient_batch_size):
            logits: list[torch.Tensor] = []
            targets: list[float] = []
            for bag_index in order[start : start + config.patient_batch_size]:
                bag = bags[int(bag_index)]
                sampled = _sample_features(
                    bag.features,
                    config.max_instances,
                    rng,
                ).to(device)
                logit, _ = model(sampled)
                logits.append(logit)
                targets.append(float(bag.label))
            loss = F.binary_cross_entropy_with_logits(
                torch.stack(logits),
                torch.tensor(
                    targets,
                    dtype=torch.float32,
                    device=device,
                ),
                pos_weight=pos_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        history.append(
            {"epoch": epoch + 1, "loss": float(np.mean(losses))}
        )
    return {
        "state_dict": state_dict_cpu(model),
        "input_dim": input_dim,
        "hidden_dim": config.hidden_dim,
        "attention_dim": config.attention_dim,
        "dropout": config.dropout,
        "best_epoch": config.epochs,
        "history": history,
        "training_mode": "fixed_hyperparameter_refit",
        "optimization_config": asdict(config),
    }


def fit_config(
    model_name: str,
    bags: list[PatientBag],
    config: Config,
    *,
    device: str,
    seed: int,
) -> dict[str, Any]:
    if model_name == "mean_pool_logistic":
        if not isinstance(config, MeanConfig):
            raise TypeError("mean_pool_logistic requires MeanConfig")
        return fit_mean(bags, config, device=device, seed=seed)
    if not isinstance(config, MilConfig):
        raise TypeError("gated_attention_mil requires MilConfig")
    return fit_mil(bags, config, device=device, seed=seed)


def predict_config(
    model_name: str,
    checkpoint: dict[str, Any],
    bags: list[PatientBag],
    config: Config,
    *,
    device: str,
    seed: int,
) -> np.ndarray:
    if model_name == "mean_pool_logistic":
        return predict_mean_pool(checkpoint, bags, device=device)
    if not isinstance(config, MilConfig):
        raise TypeError("gated_attention_mil requires MilConfig")
    return predict_mil_resampled(
        load_mil_model(checkpoint, device),
        bags,
        device=device,
        max_instances=config.max_instances,
        repeats=config.evaluation_repeats,
        seed=seed,
    )


def score_oof(
    labels: np.ndarray,
    logits: np.ndarray,
    fold_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    probabilities = sigmoid(logits)
    return {
        "auprc": float(average_precision(labels, probabilities)),
        "auroc": float(roc_auc(labels, probabilities)),
        "worst_fold_auprc": float(
            min(item["auprc"] for item in fold_metrics)
        ),
        "mean_fold_auprc": float(
            np.mean([item["auprc"] for item in fold_metrics])
        ),
        "folds": fold_metrics,
    }


def evaluate_cv(
    model_name: str,
    bags: list[PatientBag],
    folds: list[tuple[list[str], list[str]]],
    config: Config,
    *,
    device: str,
    seed: int,
    checkpoint_dir: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, int]]:
    lookup = {bag.patient_id: bag for bag in bags}
    patient_index = {
        bag.patient_id: index for index, bag in enumerate(bags)
    }
    labels = np.asarray([bag.label for bag in bags], dtype=np.int64)
    oof_logits = np.full(len(bags), np.nan, dtype=np.float64)
    fold_by_patient: dict[str, int] = {}
    fold_metrics: list[dict[str, Any]] = []
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for fold_index, (training_ids, validation_ids) in enumerate(folds):
        training = [lookup[patient_id] for patient_id in training_ids]
        validation = [lookup[patient_id] for patient_id in validation_ids]
        fold_seed = seed + 10_007 * fold_index
        checkpoint = fit_config(
            model_name,
            training,
            config,
            device=device,
            seed=fold_seed,
        )
        validation_logits = predict_config(
            model_name,
            checkpoint,
            validation,
            config,
            device=device,
            seed=fold_seed + 50_000,
        )
        validation_labels = np.asarray(
            [bag.label for bag in validation],
            dtype=np.int64,
        )
        validation_probabilities = sigmoid(validation_logits)
        fold_metrics.append(
            {
                "outer_fold": fold_index,
                "training_patients": len(training),
                "validation_patients": len(validation),
                "positives": int(validation_labels.sum()),
                "auprc": float(
                    average_precision(
                        validation_labels,
                        validation_probabilities,
                    )
                ),
                "auroc": float(
                    roc_auc(validation_labels, validation_probabilities)
                ),
            }
        )
        for patient_id, logit in zip(validation_ids, validation_logits):
            oof_logits[patient_index[patient_id]] = float(logit)
            fold_by_patient[patient_id] = fold_index
        if checkpoint_dir is not None:
            torch.save(
                checkpoint,
                checkpoint_dir / f"outer_fold_{fold_index}.pt",
            )
        del checkpoint
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    if np.any(~np.isfinite(oof_logits)):
        raise RuntimeError(f"Missing OOF logits for {model_name}")
    return (
        score_oof(labels, oof_logits, fold_metrics),
        oof_logits,
        fold_by_patient,
    )


def rank_key(item: dict[str, Any]) -> tuple[float, float, float]:
    score = item["score"]
    return (
        float(score["auprc"]),
        float(score["auroc"]),
        float(score["worst_fold_auprc"]),
    )


def mean_candidates() -> list[MeanConfig]:
    return [
        MeanConfig(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            positive_weight_power=positive_weight_power,
            epochs=epochs,
        )
        for learning_rate in (3e-3, 1e-2)
        for weight_decay in (1e-4, 1e-3, 1e-2, 1e-1)
        for positive_weight_power in (0.0, 0.5, 1.0)
        for epochs in (6, 12)
    ]


def mil_stage_one_candidates() -> list[MilConfig]:
    candidates = [
        MilConfig(
            hidden_dim=hidden_dim,
            attention_dim=attention_dim,
            dropout=0.50,
            learning_rate=learning_rate,
            weight_decay=1e-3,
            positive_weight_power=0.5,
            patient_batch_size=8,
            max_instances=max_instances,
            epochs=25,
        )
        for hidden_dim, attention_dim in ((64, 32), (128, 64))
        for learning_rate in (1e-4, 3e-4)
        for max_instances in (64, 128)
    ]
    candidates.extend(
        [
            MilConfig(
                hidden_dim=256,
                attention_dim=128,
                dropout=0.25,
                learning_rate=1e-4,
                weight_decay=1e-4,
                positive_weight_power=1.0,
                patient_batch_size=8,
                max_instances=512,
                epochs=10,
            ),
            MilConfig(
                hidden_dim=128,
                attention_dim=64,
                dropout=0.25,
                learning_rate=3e-4,
                weight_decay=1e-3,
                positive_weight_power=0.5,
                patient_batch_size=8,
                max_instances=128,
                epochs=25,
            ),
            MilConfig(
                hidden_dim=128,
                attention_dim=64,
                dropout=0.50,
                learning_rate=3e-4,
                weight_decay=1e-2,
                positive_weight_power=0.5,
                patient_batch_size=8,
                max_instances=128,
                epochs=25,
            ),
            MilConfig(
                hidden_dim=128,
                attention_dim=64,
                dropout=0.50,
                learning_rate=3e-4,
                weight_decay=1e-3,
                positive_weight_power=1.0,
                patient_batch_size=16,
                max_instances=128,
                epochs=25,
            ),
        ]
    )
    return candidates


def deduplicate(values: Iterable[MilConfig]) -> list[MilConfig]:
    unique: list[MilConfig] = []
    seen: set[str] = set()
    for value in values:
        key = json.dumps(asdict(value), sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(value)
    return unique


def search(
    model_name: str,
    bags: list[PatientBag],
    folds: list[tuple[list[str], list[str]]],
    candidates: list[Config],
    *,
    device: str,
    seed: int,
    stage: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for candidate_index, config in enumerate(candidates, start=1):
        started = time.time()
        score, _, _ = evaluate_cv(
            model_name,
            bags,
            folds,
            config,
            device=device,
            seed=seed,
        )
        item = {
            "config": asdict(config),
            "score": score,
            "elapsed_seconds": float(time.time() - started),
        }
        results.append(item)
        print(
            f"SEARCH {stage} {candidate_index}/{len(candidates)} "
            f"AUPRC={score['auprc']:.4f} "
            f"AUROC={score['auroc']:.4f} "
            f"WORST_AP={score['worst_fold_auprc']:.4f}",
            flush=True,
        )
    results.sort(key=rank_key, reverse=True)
    return results


def config_from_payload(model_name: str, payload: dict[str, Any]) -> Config:
    if model_name == "mean_pool_logistic":
        return MeanConfig(**payload)
    return MilConfig(**payload)


def calibrate(
    calibration_logits: np.ndarray,
    calibration_labels: np.ndarray,
    test_logits: np.ndarray,
    *,
    primary_target: float,
    high_target: float,
) -> dict[str, Any]:
    fit = _stable_platt_fit(calibration_logits, calibration_labels)
    slope = float(fit["slope"])
    intercept = float(fit["intercept"])
    calibration_probabilities = apply_platt(
        calibration_logits,
        slope,
        intercept,
    )
    test_probabilities = apply_platt(test_logits, slope, intercept)
    return {
        "fit": fit,
        "slope": slope,
        "intercept": intercept,
        "calibration_probabilities": calibration_probabilities,
        "test_probabilities": test_probabilities,
        "primary_threshold": float(
            threshold_at_sensitivity(
                calibration_labels,
                calibration_probabilities,
                target_sensitivity=primary_target,
            )
        ),
        "high_threshold": float(
            threshold_at_sensitivity(
                calibration_labels,
                calibration_probabilities,
                target_sensitivity=high_target,
            )
        ),
    }


def write_capped_attention(
    path: Path,
    checkpoint: dict[str, Any],
    bags: list[PatientBag],
    config: MilConfig,
    *,
    device: str,
    seed: int,
) -> None:
    model = load_mil_model(checkpoint, device)
    model.eval()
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
        with torch.inference_mode():
            for bag in bags:
                rng = np.random.default_rng(
                    seed + _stable_patient_seed(bag.patient_id)
                )
                if len(bag.features) > config.max_instances:
                    selected = np.sort(
                        rng.choice(
                            len(bag.features),
                            size=config.max_instances,
                            replace=False,
                        )
                    )
                else:
                    selected = np.arange(len(bag.features))
                _, attention = model(bag.features[selected].to(device))
                weights = attention.detach().cpu().numpy()
                order = np.argsort(-weights)[: min(20, len(weights))]
                for rank, local_index in enumerate(order, start=1):
                    source_index = int(selected[int(local_index)])
                    writer.writerow(
                        {
                            "patient_id": bag.patient_id,
                            "label": bag.label,
                            "rank": rank,
                            "attention": f"{weights[int(local_index)]:.12f}",
                            "slide_id": str(
                                bag.slide_ids[source_index]
                            ),
                            "tile_path": str(bag.paths[source_index]),
                        }
                    )


def finalize_model(
    model_name: str,
    config: Config,
    *,
    modeling: list[PatientBag],
    calibration: list[PatientBag],
    test: list[PatientBag],
    folds: list[tuple[list[str], list[str]]],
    output: Path,
    device: str,
    seed: int,
    bootstrap: int,
    primary_target: float,
    high_target: float,
) -> tuple[dict[str, Any], np.ndarray]:
    model_dir = output / model_name
    cv_score, oof_logits, fold_by_patient = evaluate_cv(
        model_name,
        modeling,
        folds,
        config,
        device=device,
        seed=seed,
        checkpoint_dir=model_dir,
    )
    final_checkpoint = fit_config(
        model_name,
        modeling,
        config,
        device=device,
        seed=seed + 900_000,
    )
    all_final_logits = predict_config(
        model_name,
        final_checkpoint,
        calibration + test,
        config,
        device=device,
        seed=seed + 950_000,
    )
    torch.save(final_checkpoint, model_dir / "final_model.pt")
    if model_name == "gated_attention_mil":
        if not isinstance(config, MilConfig):
            raise TypeError("Expected MilConfig")
        write_capped_attention(
            model_dir / "test_attention_top_tiles_exploratory.csv",
            final_checkpoint,
            test,
            config,
            device=device,
            seed=seed + 970_000,
        )
    n_calibration = len(calibration)
    calibration_logits = np.asarray(
        all_final_logits[:n_calibration],
        dtype=np.float64,
    )
    test_logits = np.asarray(
        all_final_logits[n_calibration:],
        dtype=np.float64,
    )
    modeling_labels = np.asarray(
        [bag.label for bag in modeling],
        dtype=np.int64,
    )
    calibration_labels = np.asarray(
        [bag.label for bag in calibration],
        dtype=np.int64,
    )
    test_labels = np.asarray(
        [bag.label for bag in test],
        dtype=np.int64,
    )
    calibrated = calibrate(
        calibration_logits,
        calibration_labels,
        test_logits,
        primary_target=primary_target,
        high_target=high_target,
    )
    threshold = calibrated["primary_threshold"]
    probabilities = calibrated["test_probabilities"]
    calibration_probabilities = calibrated["calibration_probabilities"]
    modeling_metrics = binary_metrics(
        modeling_labels,
        sigmoid(oof_logits),
        0.5,
    )
    calibration_metrics = binary_metrics(
        calibration_labels,
        calibration_probabilities,
        threshold,
    )
    test_metrics = binary_metrics(test_labels, probabilities, threshold)
    high_calibration_metrics = binary_metrics(
        calibration_labels,
        calibration_probabilities,
        calibrated["high_threshold"],
    )
    high_test_metrics = binary_metrics(
        test_labels,
        probabilities,
        calibrated["high_threshold"],
    )
    intervals = bootstrap_intervals(
        test_labels,
        probabilities,
        threshold,
        repetitions=bootstrap,
        seed=seed,
    )
    _write_predictions(
        model_dir / "patient_predictions.csv",
        modeling_bags=modeling,
        calibration_bags=calibration,
        test_bags=test,
        oof_logits=oof_logits,
        calibration_logits=calibration_logits,
        test_logits=test_logits,
        calibration_probabilities=calibration_probabilities,
        test_probabilities=probabilities,
        fold_by_patient=fold_by_patient,
        threshold=threshold,
    )
    _write_fold_manifest(
        model_dir / "modeling_outer_folds.csv",
        modeling,
        fold_by_patient,
    )
    _plot_diagnostics(
        model_dir / "predefined_test_diagnostics.png",
        model_name=model_name,
        labels=test_labels,
        probabilities=probabilities,
    )
    result = {
        "model": model_name,
        "role": (
            "primary" if model_name == "gated_attention_mil" else "baseline"
        ),
        "protocol": (
            "post-hoc optimization; hyperparameters selected only from "
            "modeling-patient CV; calibration holdout used only for Platt "
            "and frozen operating points"
        ),
        "post_hoc_optimization": True,
        "selection_objective": (
            "OOF AUPRC, then AUROC, then worst-fold AUPRC"
        ),
        "optimization_config": asdict(config),
        "final_epoch": config.epochs,
        "selected_epochs": [config.epochs for _ in folds],
        "platt_slope_from_calibration_holdout": calibrated["slope"],
        "platt_intercept_from_calibration_holdout": calibrated["intercept"],
        "platt_calibration_fit": calibrated["fit"],
        "threshold_from_calibration_holdout": threshold,
        "target_calibration_sensitivity": primary_target,
        "threshold_policy": (
            "maximum specificity with empirical calibration sensitivity "
            f">= {primary_target:.3f}"
        ),
        "modeling_oof_selection_score": cv_score,
        "modeling_oof_metrics_at_0_5": asdict(modeling_metrics),
        "calibration_holdout_metrics": asdict(calibration_metrics),
        "predefined_test_metrics": asdict(test_metrics),
        "predefined_test_95ci": intervals,
        "predefined_test_calibration": calibration_intercept_slope(
            test_labels,
            probabilities,
        ),
        "secondary_high_sensitivity_operating_point": {
            "target_calibration_sensitivity": high_target,
            "threshold": calibrated["high_threshold"],
            "calibration_holdout_metrics": asdict(
                high_calibration_metrics
            ),
            "predefined_test_metrics": asdict(high_test_metrics),
        },
        "folds": cv_score["folds"],
        "final_checkpoint": _serialisable_checkpoint(final_checkpoint),
        "zero_division": 0,
    }
    write_json(model_dir / "results.json", result)
    return result, np.asarray(probabilities, dtype=np.float64)


def legacy_summary(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    comparison: dict[str, Any] = {
        "note": (
            "Descriptive post-hoc comparison; optimized threshold policy "
            "differs from the legacy 0.95 policy."
        ),
        "models": {},
    }
    for result in results:
        model_name = result["model"]
        legacy = json.loads(
            (LEGACY_RESULTS / model_name / "results.json").read_text(
                encoding="utf-8"
            )
        )
        old_metrics = legacy["predefined_test_metrics"]
        new_metrics = result["predefined_test_metrics"]
        comparison["models"][model_name] = {
            "legacy": old_metrics,
            "optimized": new_metrics,
            "delta": {
                metric: float(new_metrics[metric] - old_metrics[metric])
                for metric in (
                    "auroc",
                    "auprc",
                    "accuracy",
                    "balanced_accuracy",
                    "sensitivity",
                    "specificity",
                    "f1",
                    "brier",
                )
            },
        }
    return comparison


def make_report(
    metadata: dict[str, Any],
    results: list[dict[str, Any]],
    comparison: dict[str, Any],
) -> str:
    names = {
        "mean_pool_logistic": "优化均值池化模型",
        "gated_attention_mil": "优化门控注意力 MIL",
    }
    lines = [
        "# TCGA-CRC-DX 患者级 MSI 预测：参数优化实验",
        "",
        "> 本轮是在旧版 TEST 已被查看后开展的 post-hoc 探索性优化。候选"
        "超参数仅根据 225 名 modeling 患者的交叉验证选择；56 名 calibration "
        "患者只用于 Platt 和阈值。尽管没有用 TEST 选候选，本轮 TEST 结果"
        "仍不等同于全新盲测，正式结论需外部队列确认。",
        "",
        "## 选择目标",
        "",
        "- 主指标：患者级 OOF AUPRC；依次用 AUROC、最差折 AUPRC 打破并列。",
        f"- 主工作点：calibration 经验灵敏度 ≥ "
        f"{metadata['target_sensitivity']:.3f} 时最大化特异度。",
        f"- 次要高敏工作点：calibration 经验灵敏度 ≥ "
        f"{metadata['high_sensitivity_operating_point']:.3f}。",
        "- 不单独优化 raw accuracy：TEST 阴性占 85.2%，全判阴性的准确率"
        "已经是 85.2%。",
        "",
        "## 主工作点 TEST 结果",
        "",
        "| 模型 | AUROC | AUPRC | Accuracy | Balanced accuracy | "
        "Sensitivity | Specificity | F1 | TP/FP/TN/FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result["predefined_test_metrics"]
        lines.append(
            f"| {names[result['model']]} | {metrics['auroc']:.3f} | "
            f"{metrics['auprc']:.3f} | {metrics['accuracy']:.3f} | "
            f"{metrics['balanced_accuracy']:.3f} | "
            f"{metrics['sensitivity']:.3f} | {metrics['specificity']:.3f} | "
            f"{metrics['f1']:.3f} | "
            f"{metrics['tp']}/{metrics['fp']}/{metrics['tn']}/{metrics['fn']} |"
        )
    lines.extend(
        [
            "",
            "## 次要 0.95 高敏工作点",
            "",
            "| 模型 | 阈值 | Accuracy | Balanced accuracy | Sensitivity | "
            "Specificity | TP/FP/TN/FN |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for result in results:
        secondary = result["secondary_high_sensitivity_operating_point"]
        metrics = secondary["predefined_test_metrics"]
        lines.append(
            f"| {names[result['model']]} | {secondary['threshold']:.4f} | "
            f"{metrics['accuracy']:.3f} | {metrics['balanced_accuracy']:.3f} | "
            f"{metrics['sensitivity']:.3f} | {metrics['specificity']:.3f} | "
            f"{metrics['tp']}/{metrics['fp']}/{metrics['tn']}/{metrics['fn']} |"
        )
    lines.extend(["", "## 与旧版的描述性变化", ""])
    for model_name in MODEL_NAMES:
        delta = comparison["models"][model_name]["delta"]
        lines.append(
            f"- {names[model_name]}：ΔAUROC={delta['auroc']:+.3f}，"
            f"ΔAUPRC={delta['auprc']:+.3f}，"
            f"ΔAccuracy={delta['accuracy']:+.3f}，"
            f"ΔBalanced accuracy={delta['balanced_accuracy']:+.3f}，"
            f"ΔSensitivity={delta['sensitivity']:+.3f}，"
            f"ΔSpecificity={delta['specificity']:+.3f}。"
        )
    lines.extend(["", "## 锁定参数", ""])
    for result in results:
        lines.extend(
            [
                f"### {names[result['model']]}",
                "",
                "```json",
                json.dumps(
                    result["optimization_config"],
                    ensure_ascii=False,
                    indent=2,
                ),
                "```",
                "",
                f"OOF AUPRC={result['modeling_oof_selection_score']['auprc']:.3f}，"
                f"OOF AUROC={result['modeling_oof_selection_score']['auroc']:.3f}。",
                "",
            ]
        )
    lines.extend(
        [
            "## 局限",
            "",
            "- calibration 只有 8 个 MSI-H，经验灵敏度以 12.5 个百分点跳变。",
            "- TEST 已在旧实验中查看，本轮数值只能作为探索性更新。",
            "- bootstrap 区间不包含重新训练、选参、校准与阈值选择的不确定性。",
            "- 模型不能替代 MMR-IHC、MSI-PCR 或 NGS。",
        ]
    )
    return "\n".join(lines) + "\n"


def validate_predictions(
    output: Path,
    *,
    modeling: list[PatientBag],
    calibration: list[PatientBag],
    test: list[PatientBag],
) -> list[str]:
    expected = {
        "modeling_oof": len(modeling),
        "calibration_holdout": len(calibration),
        "predefined_test": len(test),
    }
    messages: list[str] = []
    for model_name in MODEL_NAMES:
        with (
            output / model_name / "patient_predictions.csv"
        ).open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != sum(expected.values()):
            raise RuntimeError(f"Wrong row count for {model_name}")
        if len({row["patient_id"] for row in rows}) != len(rows):
            raise RuntimeError(f"Duplicate patient for {model_name}")
        counts = {
            split: sum(row["split"] == split for row in rows)
            for split in expected
        }
        if counts != expected:
            raise RuntimeError(
                f"Split mismatch for {model_name}: {counts}"
            )
        if any(
            row["threshold"] or row["prediction"]
            for row in rows
            if row["split"] == "modeling_oof"
        ):
            raise RuntimeError(f"OOF threshold leakage for {model_name}")
        messages.append(
            f"{model_name}: {len(rows)} patients; {counts}"
        )
    attention_path = (
        output
        / "gated_attention_mil"
        / "test_attention_top_tiles_exploratory.csv"
    )
    with attention_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        attention = list(csv.DictReader(handle))
    if {row["patient_id"] for row in attention} != {
        bag.patient_id for bag in test
    }:
        raise RuntimeError("Attention coverage mismatch")
    if any(not Path(row["tile_path"]).is_file() for row in attention):
        raise RuntimeError("Missing attention tile")
    messages.append(
        f"attention: {len(attention)} rows / {len(test)} TEST patients"
    )
    return messages


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise RuntimeError(
            f"Output is not empty: {output}. Use --resume or a new path."
        )
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("LOAD TRAIN features; TEST is not loaded during search", flush=True)
    original_train = load_feature_bags(args.features.resolve(), "train")
    modeling, calibration = stratified_calibration_split(
        original_train,
        fraction=args.calibration_fraction,
        seed=args.seed,
    )
    if {bag.patient_id for bag in modeling} & {
        bag.patient_id for bag in calibration
    }:
        raise RuntimeError("Modeling/calibration leakage")
    labels = {bag.patient_id: bag.label for bag in modeling}
    five_folds = stratified_patient_folds(
        labels,
        args.folds,
        args.seed,
    )
    three_folds = stratified_patient_folds(labels, 3, args.seed)
    _write_development_split(
        output / "development_split.csv",
        modeling,
        calibration,
    )
    search_path = output / "hyperparameter_search.json"
    if args.resume and search_path.is_file():
        search_payload = json.loads(
            search_path.read_text(encoding="utf-8")
        )
        print("RESUME frozen search results", flush=True)
    else:
        mean_results = search(
            "mean_pool_logistic",
            modeling,
            five_folds,
            mean_candidates(),
            device=args.device,
            seed=args.seed,
            stage="mean",
        )
        stage_one = search(
            "gated_attention_mil",
            modeling,
            three_folds,
            mil_stage_one_candidates(),
            device=args.device,
            seed=args.seed + 400_000,
            stage="MIL-1",
        )
        stage_two_configs: list[MilConfig] = []
        for item in stage_one[:4]:
            config = MilConfig(**item["config"])
            stage_two_configs.append(
                replace(config, positive_weight_power=0.5)
            )
            stage_two_configs.append(
                replace(config, positive_weight_power=1.0)
            )
        stage_two = search(
            "gated_attention_mil",
            modeling,
            five_folds,
            deduplicate(stage_two_configs),
            device=args.device,
            seed=args.seed + 500_000,
            stage="MIL-2",
        )
        search_payload = {
            "protocol": {
                "post_hoc": True,
                "candidate_selection_data": "modeling patients only",
                "calibration_used_for_candidate_selection": False,
                "test_loaded_during_search": False,
                "primary_objective": "OOF AUPRC",
                "tie_breakers": ["OOF AUROC", "worst-fold AUPRC"],
                "seed": args.seed,
            },
            "data": {
                "modeling_patients": len(modeling),
                "modeling_positives": int(
                    sum(bag.label for bag in modeling)
                ),
                "calibration_patients_excluded_from_search": len(
                    calibration
                ),
            },
            "mean_pool_logistic": {
                "selected_config": mean_results[0]["config"],
                "candidate_count": len(mean_results),
                "top_candidates": mean_results[:20],
            },
            "gated_attention_mil": {
                "selected_config": stage_two[0]["config"],
                "stage_one_candidates": stage_one,
                "stage_two_candidates": stage_two,
            },
        }
        write_json(search_path, search_payload)
    if args.search_only:
        return {
            "status": "SEARCH_COMPLETE",
            "output": str(output),
            "elapsed_seconds": time.time() - started,
            "selected": {
                name: search_payload[name]["selected_config"]
                for name in MODEL_NAMES
            },
        }
    print(
        "SEARCH frozen; now loading TEST for final exploratory evaluation",
        flush=True,
    )
    test = load_feature_bags(args.features.resolve(), "test")
    if {bag.patient_id for bag in original_train} & {
        bag.patient_id for bag in test
    }:
        raise RuntimeError("TRAIN/TEST patient leakage")
    metadata: dict[str, Any] = {
        "started_at_unix": started,
        "feature_dir": str(args.features.resolve()),
        "output_dir": str(output),
        "device": args.device,
        "seed": args.seed,
        "n_splits": args.folds,
        "bootstrap_repetitions": args.bootstrap,
        "target_sensitivity": args.target_sensitivity,
        "high_sensitivity_operating_point": args.high_sensitivity,
        "calibration_fraction": args.calibration_fraction,
        "analysis_type": "post_hoc_hyperparameter_optimization",
        "protocol": {
            "search": "modeling-patient CV only",
            "calibration_holdout": "Platt and threshold selection only",
            "test": (
                "exploratory final evaluation; legacy TEST was already viewed"
            ),
        },
        "environment": _environment_snapshot(),
        "data": {
            "original_train": _summary(original_train),
            "modeling": _summary(modeling),
            "calibration_holdout": _summary(calibration),
            "test": _summary(test),
        },
        "selected_hyperparameters": {
            name: search_payload[name]["selected_config"]
            for name in MODEL_NAMES
        },
    }
    write_json(output / "run_metadata.json", metadata)
    results: list[dict[str, Any]] = []
    test_probabilities: dict[str, np.ndarray] = {}
    for model_index, model_name in enumerate(MODEL_NAMES):
        config = config_from_payload(
            model_name,
            search_payload[model_name]["selected_config"],
        )
        print(
            f"FINAL {model_name} {json.dumps(asdict(config), sort_keys=True)}",
            flush=True,
        )
        result, probabilities = finalize_model(
            model_name,
            config,
            modeling=modeling,
            calibration=calibration,
            test=test,
            folds=five_folds,
            output=output,
            device=args.device,
            seed=args.seed + 700_000 * model_index,
            bootstrap=args.bootstrap,
            primary_target=args.target_sensitivity,
            high_target=args.high_sensitivity,
        )
        results.append(result)
        test_probabilities[model_name] = probabilities
    test_labels = np.asarray(
        [bag.label for bag in test],
        dtype=np.int64,
    )
    within_run = {
        metric: paired_bootstrap_difference(
            test_labels,
            test_probabilities["gated_attention_mil"],
            test_probabilities["mean_pool_logistic"],
            metric=metric,
            repetitions=args.bootstrap,
            seed=args.seed + offset,
        )
        for metric, offset in (("auroc", 31), ("auprc", 47))
    }
    write_json(output / "paired_model_comparison.json", within_run)
    comparison = legacy_summary(results)
    write_json(output / "optimization_comparison.json", comparison)
    metadata["results"] = results
    metadata["completed_at_unix"] = time.time()
    metadata["elapsed_seconds"] = (
        metadata["completed_at_unix"] - metadata["started_at_unix"]
    )
    write_json(output / "experiment_results.json", metadata)
    write_json(output / "run_metadata.json", metadata)
    (output / "REPORT.md").write_text(
        make_report(metadata, results, comparison),
        encoding="utf-8",
    )
    validation_messages = validate_predictions(
        output,
        modeling=modeling,
        calibration=calibration,
        test=test,
    )
    (output / "VALIDATION.md").write_text(
        "# 参数优化实验产物验证\n\n"
        + "\n".join(
            f"- PASS: {message}" for message in validation_messages
        )
        + "\n- PASS: candidate search did not load TEST.\n"
        + "- NOTE: optimized TEST estimates are post-hoc exploratory because "
        "the legacy TEST had already been viewed.\n",
        encoding="utf-8",
    )
    return {
        "status": "COMPLETE",
        "output": str(output),
        "elapsed_seconds": metadata["elapsed_seconds"],
        "selected": metadata["selected_hyperparameters"],
        "results": {
            item["model"]: item["predefined_test_metrics"]
            for item in results
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Development-only hyperparameter search followed by one frozen "
            "post-hoc calibration/TEST evaluation."
        )
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    parser.add_argument("--target-sensitivity", type=float, default=0.875)
    parser.add_argument("--high-sensitivity", type=float, default=0.95)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse hyperparameter_search.json and proceed to final fitting.",
    )
    return parser


def main() -> None:
    result = run(build_parser().parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
