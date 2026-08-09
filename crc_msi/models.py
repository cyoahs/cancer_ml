from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .metrics import roc_auc


@dataclass
class PatientBag:
    patient_id: str
    label: int
    split: str
    features: torch.Tensor
    slide_ids: np.ndarray
    paths: np.ndarray


def load_feature_bags(feature_dir: Path, split: str) -> list[PatientBag]:
    split_dir = feature_dir / split
    files = sorted(split_dir.glob("*.npz"))
    if not files:
        raise RuntimeError(f"No patient feature files found in {split_dir}")
    bags: list[PatientBag] = []
    seen: set[str] = set()
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            patient_id = str(data["patient_id"].item())
            label = int(data["label"].item())
            stored_split = str(data["split"].item())
            feature_array = data["features"].astype(np.float32, copy=True)
            slide_ids = data["slide_ids"].copy()
            paths = data["paths"].copy()
        if patient_id in seen:
            raise RuntimeError(f"Duplicate patient feature bag: {patient_id}")
        if stored_split != split:
            raise RuntimeError(
                f"{path.name} says split={stored_split!r}, expected {split!r}"
            )
        if feature_array.ndim != 2 or feature_array.shape[0] == 0:
            raise RuntimeError(f"Invalid feature array in {path}")
        if len(slide_ids) != len(feature_array) or len(paths) != len(feature_array):
            raise RuntimeError(f"Feature metadata length mismatch in {path}")
        seen.add(patient_id)
        bags.append(
            PatientBag(
                patient_id=patient_id,
                label=label,
                split=split,
                features=torch.from_numpy(feature_array),
                slide_ids=slide_ids,
                paths=paths,
            )
        )
    return bags


class MeanPoolLogistic(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(input_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features).squeeze(-1)


class GatedAttentionMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.attention_v = nn.Linear(hidden_dim, attention_dim)
        self.attention_u = nn.Linear(hidden_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(features)
        attention = torch.tanh(self.attention_v(embedded))
        attention = attention * torch.sigmoid(self.attention_u(embedded))
        attention_logits = self.attention_w(attention).squeeze(-1)
        attention_weights = torch.softmax(attention_logits, dim=0)
        pooled = torch.sum(
            attention_weights.unsqueeze(-1) * embedded, dim=0
        )
        logit = self.classifier(pooled).squeeze(-1)
        return logit, attention_weights


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _sample_bag(
    features: torch.Tensor,
    maximum: int | None,
    generator: np.random.Generator,
) -> torch.Tensor:
    if maximum is None or maximum <= 0 or len(features) <= maximum:
        return features
    selected = np.sort(generator.choice(len(features), size=maximum, replace=False))
    return features[torch.from_numpy(selected)]


def _labels_and_probabilities(
    logits: np.ndarray, bags: list[PatientBag]
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray([bag.label for bag in bags], dtype=np.int64)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    return labels, probabilities


def patient_mean_features(bags: list[PatientBag]) -> torch.Tensor:
    patient_vectors: list[torch.Tensor] = []
    for bag in bags:
        slide_vectors: list[torch.Tensor] = []
        for slide_id in np.unique(bag.slide_ids):
            mask = torch.from_numpy(bag.slide_ids == slide_id)
            slide_vectors.append(bag.features[mask].mean(dim=0))
        patient_vectors.append(torch.stack(slide_vectors, dim=0).mean(dim=0))
    return torch.stack(patient_vectors, dim=0)


def train_mean_pool_fold(
    training_bags: list[PatientBag],
    validation_bags: list[PatientBag],
    *,
    device: str,
    seed: int,
    learning_rate: float = 1e-2,
    weight_decay: float = 1e-4,
    epochs: int = 400,
    patience: int = 40,
) -> dict:
    set_reproducible_seed(seed)
    train_features = patient_mean_features(training_bags)
    val_features = patient_mean_features(validation_bags)
    feature_mean = train_features.mean(dim=0)
    feature_std = train_features.std(dim=0).clamp_min(1e-6)
    train_features = ((train_features - feature_mean) / feature_std).to(device)
    val_features = ((val_features - feature_mean) / feature_std).to(device)
    train_labels = torch.tensor(
        [bag.label for bag in training_bags],
        dtype=torch.float32,
        device=device,
    )
    val_label_array = np.asarray(
        [bag.label for bag in validation_bags], dtype=np.int64
    )
    input_dim = int(train_features.shape[1])
    model = MeanPoolLogistic(input_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    positives = max(float(train_labels.sum().item()), 1.0)
    negatives = max(float(len(train_labels) - positives), 1.0)
    pos_weight = torch.tensor(negatives / positives, device=device)

    best_auc = -float("inf")
    best_epoch = -1
    best_state = _state_dict_cpu(model)
    history: list[dict[str, float | int]] = []
    stale_epochs = 0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_features)
        loss = F.binary_cross_entropy_with_logits(
            logits, train_labels, pos_weight=pos_weight
        )
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_logits = model(val_features).detach().cpu().numpy()
        _, validation_probabilities = _labels_and_probabilities(
            validation_logits, validation_bags
        )
        validation_auc = roc_auc(
            val_label_array, validation_probabilities
        )
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(loss.item()),
                "validation_auroc": float(validation_auc),
            }
        )
        if validation_auc > best_auc + 1e-6:
            best_auc = validation_auc
            best_epoch = epoch + 1
            best_state = _state_dict_cpu(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    return {
        "state_dict": best_state,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "input_dim": input_dim,
        "best_epoch": best_epoch,
        "best_validation_auroc": best_auc,
        "history": history,
    }


def predict_mean_pool(
    checkpoint: dict,
    bags: list[PatientBag],
    *,
    device: str,
) -> np.ndarray:
    model = MeanPoolLogistic(checkpoint["input_dim"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    features = patient_mean_features(bags)
    features = (
        features - checkpoint["feature_mean"]
    ) / checkpoint["feature_std"]
    model.eval()
    with torch.inference_mode():
        return model(features.to(device)).detach().cpu().numpy()


def predict_mil(
    model: GatedAttentionMIL,
    bags: list[PatientBag],
    *,
    device: str,
    return_attention: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    logits: list[float] = []
    attentions: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for bag in bags:
            logit, attention = model(bag.features.to(device))
            logits.append(float(logit.detach().cpu().item()))
            if return_attention:
                attentions[bag.patient_id] = attention.detach().cpu().numpy()
    return np.asarray(logits, dtype=np.float64), attentions


def train_mil_fold(
    training_bags: list[PatientBag],
    validation_bags: list[PatientBag],
    *,
    device: str,
    seed: int,
    hidden_dim: int = 256,
    attention_dim: int = 128,
    dropout: float = 0.25,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    epochs: int = 50,
    patience: int = 8,
    patient_batch_size: int = 8,
    max_instances: int | None = 512,
) -> dict:
    set_reproducible_seed(seed)
    input_dim = int(training_bags[0].features.shape[1])
    if any(int(bag.features.shape[1]) != input_dim for bag in training_bags):
        raise RuntimeError("Patient bags have inconsistent feature dimensions")
    model = GatedAttentionMIL(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        attention_dim=attention_dim,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    labels = np.asarray([bag.label for bag in training_bags])
    positives = max(int(labels.sum()), 1)
    negatives = max(int((labels == 0).sum()), 1)
    pos_weight = torch.tensor(
        negatives / positives, dtype=torch.float32, device=device
    )
    validation_labels = np.asarray(
        [bag.label for bag in validation_bags], dtype=np.int64
    )

    best_auc = -float("inf")
    best_epoch = -1
    best_state = _state_dict_cpu(model)
    history: list[dict[str, float | int]] = []
    stale_epochs = 0
    for epoch in range(epochs):
        model.train()
        epoch_rng = np.random.default_rng(seed + epoch)
        order = epoch_rng.permutation(len(training_bags))
        losses: list[float] = []
        for batch_start in range(0, len(order), patient_batch_size):
            indices = order[batch_start : batch_start + patient_batch_size]
            batch_logits: list[torch.Tensor] = []
            batch_labels: list[float] = []
            for index in indices:
                bag = training_bags[int(index)]
                sampled = _sample_bag(
                    bag.features, max_instances, epoch_rng
                ).to(device)
                logit, _ = model(sampled)
                batch_logits.append(logit)
                batch_labels.append(float(bag.label))
            logits = torch.stack(batch_logits)
            target = torch.tensor(
                batch_labels, dtype=torch.float32, device=device
            )
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=pos_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

        validation_logits, _ = predict_mil(
            model, validation_bags, device=device
        )
        _, validation_probabilities = _labels_and_probabilities(
            validation_logits, validation_bags
        )
        validation_auc = roc_auc(
            validation_labels, validation_probabilities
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
            best_state = _state_dict_cpu(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    return {
        "state_dict": best_state,
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "attention_dim": attention_dim,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "best_validation_auroc": best_auc,
        "history": history,
    }


def load_mil_model(checkpoint: dict, device: str) -> GatedAttentionMIL:
    model = GatedAttentionMIL(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        attention_dim=checkpoint["attention_dim"],
        dropout=checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model
