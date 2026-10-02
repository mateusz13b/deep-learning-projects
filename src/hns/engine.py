from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import pickle
import random

import numpy as np
from sklearn.base import clone
from sklearn.metrics import hinge_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import MODEL_CNN, MODEL_LSTM, MODEL_MLP, MODEL_SVM, TrainingConfig
from .dataset import FeatureDataset, SequenceDataset, limit_bundle, load_split
from .metrics import compute_required_metrics, save_confusion_matrix, save_history_plots, save_json, save_learning_curve_plots
from .models import CNN1DClassifier, LSTMClassifier, MLPClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_torch_model(model_name: str, variant: str, input_shape: tuple[int, ...], num_classes: int) -> nn.Module:
    if model_name == MODEL_MLP:
        return MLPClassifier(input_size=input_shape[0], num_classes=num_classes, variant=variant)
    if model_name == MODEL_LSTM:
        return LSTMClassifier(input_size=input_shape[-1], num_classes=num_classes, variant=variant)
    if model_name == MODEL_CNN:
        return CNN1DClassifier(input_channels=input_shape[0], num_classes=num_classes, variant=variant)
    raise ValueError(f"Unsupported torch model: {model_name}")


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    name = config.optimizer.lower()
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


def train_svm(processed_dir: Path, results_dir: Path, config: TrainingConfig) -> dict[str, object]:
    train = load_split(processed_dir, "train")
    val = load_split(processed_dir, "val")
    train = limit_bundle(train, config.max_train_samples)
    val = limit_bundle(val, config.max_val_samples)

    if config.variant == "small":
        model = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
    elif config.variant == "dropout":
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale"))
    else:
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))

    model.fit(train.x_features, train.y)
    pred = model.predict(val.x_features)
    metrics = compute_required_metrics(val.y, pred)
    payload: dict[str, object] = {
        "model_name": MODEL_SVM,
        "variant": config.variant,
        "split": "val",
        **metrics,
        "config": asdict(config),
    }
    checkpoint_path = results_dir / "checkpoints" / f"{MODEL_SVM}_{config.variant}.pkl"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("wb") as f:
        pickle.dump(model, f)
    save_json(results_dir / "metrics" / f"{MODEL_SVM}_{config.variant}_val_metrics.json", payload)
    return payload


def _make_dataset(model_name: str, bundle):
    if model_name == MODEL_MLP:
        return FeatureDataset(bundle)
    if model_name == MODEL_CNN:
        return SequenceDataset(bundle, channels_first=True)
    return SequenceDataset(bundle, channels_first=False)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total_loss += float(loss.item()) * len(y)
        total += len(y)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def predict_torch(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for x, y in loader:
        logits = model(x.to(device))
        y_true.extend(y.tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return y_true, y_pred


@torch.no_grad()
def evaluate_torch_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)
        total_loss += float(loss.item()) * len(y)
        total += len(y)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    return total_loss / max(total, 1), y_true, y_pred


def evaluate_svm_split(model, bundle) -> dict[str, float]:
    y_pred = model.predict(bundle.x_features).tolist()
    metrics = compute_required_metrics(bundle.y, y_pred)
    scores = model.decision_function(bundle.x_features)
    return {
        "loss": float(hinge_loss(bundle.y, scores, labels=list(range(len(bundle.labels))))),
        **metrics,
    }


def _stratified_prefix_indices(y: np.ndarray, fraction: float) -> np.ndarray:
    indices: list[int] = []
    for label in sorted(set(y.tolist())):
        label_indices = np.flatnonzero(y == label)
        count = max(1, int(round(len(label_indices) * fraction)))
        indices.extend(label_indices[:count].tolist())
    return np.array(sorted(indices), dtype=np.int64)


def build_svm_learning_curve(model, train, val) -> list[dict[str, float]]:
    fractions = (0.2, 0.4, 0.6, 0.8, 1.0)
    history: list[dict[str, float]] = []
    labels = list(range(len(train.labels)))

    for step, fraction in enumerate(fractions, start=1):
        train_indices = _stratified_prefix_indices(train.y, fraction)
        curve_model = clone(model)
        x_train = train.x_features[train_indices]
        y_train = train.y[train_indices]
        curve_model.fit(x_train, y_train)

        train_pred = curve_model.predict(x_train).tolist()
        val_pred = curve_model.predict(val.x_features).tolist()
        train_scores = curve_model.decision_function(x_train)
        val_scores = curve_model.decision_function(val.x_features)
        train_metrics = compute_required_metrics(y_train, train_pred)
        val_metrics = compute_required_metrics(val.y, val_pred)

        history.append(
            {
                "epoch": float(step),
                "train_windows": float(len(train_indices)),
                "train_loss": float(hinge_loss(y_train, train_scores, labels=labels)),
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": float(hinge_loss(val.y, val_scores, labels=labels)),
                "val_accuracy": val_metrics["accuracy"],
            }
        )

    return history


def evaluate_torch_split(
    model_name: str,
    model: nn.Module,
    bundle,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    dataset = _make_dataset(model_name, bundle)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    loss, y_true, y_pred = evaluate_torch_loss(model, loader, nn.CrossEntropyLoss(), device)
    metrics = compute_required_metrics(y_true, y_pred)
    return {
        "loss": loss,
        **metrics,
    }


def train_torch_model(processed_dir: Path, results_dir: Path, config: TrainingConfig) -> dict[str, object]:
    set_seed(config.seed)
    train = limit_bundle(load_split(processed_dir, "train"), config.max_train_samples)
    val = limit_bundle(load_split(processed_dir, "val"), config.max_val_samples)

    train_ds = _make_dataset(config.model_name, train)
    val_ds = _make_dataset(config.model_name, val)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    sample_x, _ = train_ds[0]
    device = select_device(config.device)
    model = build_torch_model(config.model_name, config.variant, tuple(sample_x.shape), len(train.labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)

    best_accuracy = -1.0
    best_payload: dict[str, object] = {}
    history: list[dict[str, object]] = []
    for epoch in range(1, config.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, y_true, y_pred = evaluate_torch_loss(model, val_loader, criterion, device)
        metrics = compute_required_metrics(y_true, y_pred)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            **metrics,
        }
        history.append(row)
        print(
            f"epoch {epoch:02d} | train_loss={train_loss:.4f} | train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={metrics['accuracy']:.4f} | "
            f"val_precision={metrics['precision']:.4f} | val_recall={metrics['recall']:.4f}"
        )
        if metrics["accuracy"] >= best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_payload = {
                "model_name": config.model_name,
                "variant": config.variant,
                "epoch": epoch,
                "split": "val",
                **metrics,
                "config": asdict(config),
            }
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": asdict(config),
                "labels": train.labels,
                "input_shape": tuple(sample_x.shape),
            }
            path = results_dir / "checkpoints" / f"{config.model_name}_{config.variant}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, path)

    save_json(results_dir / "metrics" / f"{config.model_name}_{config.variant}_history.json", {"history": history})
    save_json(results_dir / "metrics" / f"{config.model_name}_{config.variant}_val_metrics.json", best_payload)
    return best_payload


def train_model(processed_dir: Path, results_dir: Path, config: TrainingConfig) -> dict[str, object]:
    if config.model_name == MODEL_SVM:
        return train_svm(processed_dir, results_dir, config)
    return train_torch_model(processed_dir, results_dir, config)


def evaluate_model(processed_dir: Path, results_dir: Path, model_name: str, variant: str, batch_size: int, device_name: str, max_test_samples: int = 0) -> dict[str, object]:
    test = limit_bundle(load_split(processed_dir, "test"), max_test_samples)
    train_val_metrics: dict[str, dict[str, float]] | None = None
    if model_name == MODEL_SVM:
        with (results_dir / "checkpoints" / f"{model_name}_{variant}.pkl").open("rb") as f:
            model = pickle.load(f)
        y_pred = model.predict(test.x_features).tolist()
        y_true = test.y.tolist()
        train = load_split(processed_dir, "train")
        val = load_split(processed_dir, "val")
        train_metrics = evaluate_svm_split(model, train)
        val_metrics = evaluate_svm_split(model, val)
        train_val_metrics = {"train": train_metrics, "val": val_metrics}
        svm_history = build_svm_learning_curve(model, train, val)
        save_json(results_dir / "metrics" / f"{model_name}_{variant}_history.json", {"history": svm_history})
        save_learning_curve_plots(
            svm_history,
            results_dir / "plots",
            model_name,
            variant,
            x_key="train_windows",
            x_label="Training windows",
        )
    else:
        checkpoint_path = results_dir / "checkpoints" / f"{model_name}_{variant}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        eval_ds = _make_dataset(model_name, test)
        sample_x, _ = eval_ds[0]
        device = select_device(device_name)
        model = build_torch_model(model_name, variant, tuple(sample_x.shape), len(test.labels)).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        y_true, y_pred = predict_torch(model, loader, device)
        if model_name in (MODEL_CNN, MODEL_MLP):
            train_metrics = evaluate_torch_split(model_name, model, load_split(processed_dir, "train"), batch_size, device)
            val_metrics = evaluate_torch_split(model_name, model, load_split(processed_dir, "val"), batch_size, device)
            train_val_metrics = {"train": train_metrics, "val": val_metrics}

    metrics = compute_required_metrics(y_true, y_pred)
    payload: dict[str, object] = {
        "model_name": model_name,
        "variant": variant,
        "split": "test",
        **metrics,
        "num_test_windows": len(y_true),
    }
    save_json(results_dir / "metrics" / f"{model_name}_{variant}_test_metrics.json", payload)
    save_confusion_matrix(
        y_true,
        y_pred,
        test.labels,
        results_dir / "metrics" / f"{model_name}_{variant}_confusion_matrix.csv",
        results_dir / "plots" / f"{model_name}_{variant}_confusion_matrix.png",
        title=f"Confusion matrix: {model_name} {variant}",
    )
    if model_name != MODEL_SVM:
        save_history_plots(
            results_dir / "metrics" / f"{model_name}_{variant}_history.json",
            results_dir / "plots",
            model_name,
            variant,
        )
    if train_val_metrics is not None:
        save_json(results_dir / "metrics" / f"{model_name}_{variant}_train_val_metrics.json", train_val_metrics)
    return payload
