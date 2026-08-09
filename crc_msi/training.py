from __future__ import annotations

import hashlib
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import roc_auc
from .models import (
    GatedAttentionMIL,
    MeanPoolLogistic,
    PatientBag,
    load_mil_model,
    patient_mean_features,
    predict_mean_pool,
    set_reproducible_seed,
)


def _state_dict_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _sample_features(
    features: torch.Tensor,
    maximum: int | None,
    rng: np.random.Generator,
) -> torch.Tensor:
    if maximum is None or maximum <= 0 or len(features) <= maximum:
        return features
    selected = np.sort(rng.choice(len(features), size=maximum, replace=False))
    return features[torch.from_numpy(selected)]


def _stable_patient_seed(patient_id: str) -> int:
    return int(hashlib.sha1(patient_id.encode("utf-8")).hexdigest()[:8], 16)


def predict_mil_resampled(
    model: GatedAttentionMIL,
    bags: list[PatientBag],
    *,
    device: str,
    max_instances: int | None,
    repeats: int,
    seed: int,
) -> np.ndarray:
    """Predict with the same bag-size cap used for training.

    Multiple deterministic patient-level subsamples reduce Monte Carlo
    variation while preventing an attention-softmax distribution shift between
    capped training bags and uncapped evaluation bags.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    model.eval()
    logits: list[float] = []
    with torch.inference_mode():
        for bag in bags:
            patient_logits: list[float] = []
            stable = _stable_patient_seed(bag.patient_id)
            for repeat in range(repeats):
                rng = np.random.default_rng(seed + stable + 1_000_003 * repeat)
                sampled = _sample_features(
                    bag.features, max_instances, rng
                ).to(device)
                logit, _ = model(sampled)
                patient_logits.append(float(logit.detach().cpu().item()))
            logits.append(float(np.mean(patient_logits)))
    return np.asarray(logits, dtype=np.float64)


def fit_mean_pool_fixed(
    training_bags: list[PatientBag],
    *,
    device: str,
    seed: int,
    epochs: int,
    learning_rate: float = 1e-2,
    weight_decay: float = 1e-4,
) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    set_reproducible_seed(seed)
    features = patient_mean_features(training_bags)
    feature_mean = features.mean(dim=0)
    feature_std = features.std(dim=0).clamp_min(1e-6)
    features = ((features - feature_mean) / feature_std).to(device)
    labels = torch.tensor(
        [bag.label for bag in training_bags],
        dtype=torch.float32,
        device=device,
    )
    positives = max(float(labels.sum().item()), 1.0)
    negatives = max(float(len(labels) - positives), 1.0)
    pos_weight = torch.tensor(negatives / positives, device=device)
    model = MeanPoolLogistic(int(features.shape[1])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    history: list[dict[str, float | int]] = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=pos_weight
        )
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch + 1, "loss": float(loss.item())})
    return {
        "state_dict": _state_dict_cpu(model),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "input_dim": int(features.shape[1]),
        "best_epoch": epochs,
        "best_validation_auroc": None,
        "history": history,
        "training_mode": "fixed_epoch_refit",
    }


def fit_mil_fixed(
    training_bags: list[PatientBag],
    *,
    device: str,
    seed: int,
    epochs: int,
    max_instances: int | None,
    hidden_dim: int = 256,
    attention_dim: int = 128,
    dropout: float = 0.25,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    patient_batch_size: int = 8,
) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    set_reproducible_seed(seed)
    input_dim = int(training_bags[0].features.shape[1])
    model = GatedAttentionMIL(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        attention_dim=attention_dim,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    label_array = np.asarray([bag.label for bag in training_bags])
    positives = max(int(label_array.sum()), 1)
    negatives = max(int((label_array == 0).sum()), 1)
    pos_weight = torch.tensor(
        negatives / positives, dtype=torch.float32, device=device
    )
    history: list[dict[str, float | int]] = []
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(training_bags))
        losses: list[float] = []
        for start in range(0, len(order), patient_batch_size):
            batch_logits: list[torch.Tensor] = []
            batch_targets: list[float] = []
            for index in order[start : start + patient_batch_size]:
                bag = training_bags[int(index)]
                sampled = _sample_features(
                    bag.features, max_instances, rng
                ).to(device)
                logit, _ = model(sampled)
                batch_logits.append(logit)
                batch_targets.append(float(bag.label))
            logits = torch.stack(batch_logits)
            target = torch.tensor(
                batch_targets, dtype=torch.float32, device=device
            )
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pos_weight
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
        "state_dict": _state_dict_cpu(model),
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "attention_dim": attention_dim,
        "dropout": dropout,
        "best_epoch": epochs,
        "best_validation_auroc": None,
        "history": history,
        "training_mode": "fixed_epoch_refit",
    }


def select_mil_epoch(
    training_bags: list[PatientBag],
    validation_bags: list[PatientBag],
    *,
    device: str,
    seed: int,
    epochs: int,
    patience: int,
    max_instances: int | None,
    evaluation_repeats: int = 3,
) -> dict:
    """Select epoch on an inner validation set using capped-bag inference."""
    set_reproducible_seed(seed)
    input_dim = int(training_bags[0].features.shape[1])
    model = GatedAttentionMIL(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=1e-4
    )
    label_array = np.asarray([bag.label for bag in training_bags])
    validation_labels = np.asarray(
        [bag.label for bag in validation_bags], dtype=np.int64
    )
    positives = max(int(label_array.sum()), 1)
    negatives = max(int((label_array == 0).sum()), 1)
    pos_weight = torch.tensor(
        negatives / positives, dtype=torch.float32, device=device
    )
    best_epoch = 1
    best_auc = -float("inf")
    stale = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(training_bags))
        losses: list[float] = []
        for start in range(0, len(order), 8):
            logits: list[torch.Tensor] = []
            targets: list[float] = []
            for index in order[start : start + 8]:
                bag = training_bags[int(index)]
                sampled = _sample_features(
                    bag.features, max_instances, rng
                ).to(device)
                logit, _ = model(sampled)
                logits.append(logit)
                targets.append(float(bag.label))
            loss = F.binary_cross_entropy_with_logits(
                torch.stack(logits),
                torch.tensor(targets, dtype=torch.float32, device=device),
                pos_weight=pos_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        validation_logits = predict_mil_resampled(
            model,
            validation_bags,
            device=device,
            max_instances=max_instances,
            repeats=evaluation_repeats,
            seed=seed + 10_000 + epoch,
        )
        validation_probability = 1.0 / (
            1.0 + np.exp(-np.clip(validation_logits, -40, 40))
        )
        validation_auc = roc_auc(
            validation_labels, validation_probability
        )
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "validation_auroc": float(validation_auc),
            }
        )
        if validation_auc > best_auc + 1e-6:
            best_auc = validation_auc
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    return {
        "best_epoch": int(best_epoch),
        "best_validation_auroc": float(best_auc),
        "history": history,
        "training_mode": "inner_epoch_selection",
    }


def median_epoch(values: list[int]) -> int:
    if not values:
        raise ValueError("at least one epoch is required")
    return max(1, int(round(median(values))))
