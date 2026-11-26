from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import random

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None

from .config import TrainingConfig
from .dataset import MaskImageDataset, load_frame, load_labels
from .metrics import compute_metrics, save_confusion_matrix, save_history_plots, save_json


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def select_device(name: str):
    if torch is None:
        raise ModuleNotFoundError("torch")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _require_torch() -> None:
    if torch is None or nn is None or DataLoader is None:
        raise ModuleNotFoundError("torch")


def _build_model(model_name: str, variant: str, num_classes: int, pretrained: bool = False):
    """Load the deliberately separate models.py implementation."""
    try:
        from .models import build_model
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.endswith("models"):
            raise NotImplementedError(
                "src/masknet/models.py is not implemented yet. "
                "Add the selected CNN, ViT and hybrid architectures first."
            ) from exc
        raise
    return build_model(
        model_name=model_name,
        variant=variant,
        num_classes=num_classes,
        pretrained=pretrained,
    )


def _run_epoch(model, loader, criterion, optimizer, device, training: bool) -> tuple[float, list[int], list[int]]:
    model.train(training)
    total_loss = 0.0
    total_items = 0
    true_values: list[int] = []
    predicted_values: list[int] = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if training and optimizer is not None:
                loss.backward()
                optimizer.step()
            predictions = logits.argmax(dim=1)
            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_items += batch_size
            true_values.extend(targets.detach().cpu().tolist())
            predicted_values.extend(predictions.detach().cpu().tolist())
    return total_loss / max(total_items, 1), true_values, predicted_values


def _optimizer(model, config: TrainingConfig):
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


def _scheduler(optimizer, config: TrainingConfig):
    """Warm up the learning rate, then reduce it with cosine decay per epoch."""
    warmup_epochs = max(0, min(config.warmup_epochs, config.epochs))
    base_lr = config.learning_rate
    min_lr = min(config.min_learning_rate, base_lr)
    total_epochs = max(config.epochs, 1)

    def learning_rate_factor(epoch_index: int) -> float:
        if warmup_epochs > 0 and epoch_index < warmup_epochs:
            return (epoch_index + 1) / warmup_epochs
        decay_epochs = max(total_epochs - warmup_epochs, 1)
        decay_position = min(max(epoch_index - warmup_epochs + 1, 0), decay_epochs)
        cosine = 0.5 * (1.0 + np.cos(np.pi * decay_position / decay_epochs))
        return (min_lr / base_lr) + (1.0 - min_lr / base_lr) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=learning_rate_factor)


def _run_dir(results_dir: Path, model_name: str, variant: str, seed: int) -> Path:
    return results_dir / "runs" / model_name / variant / f"seed_{seed}"


def train_model(processed_dir: Path, results_dir: Path, config: TrainingConfig) -> dict[str, object]:
    _require_torch()
    set_seed(config.seed)
    labels = load_labels(processed_dir)
    train_frame = load_frame(processed_dir, "train", config.max_train_samples)
    val_frame = load_frame(processed_dir, "val", config.max_val_samples)
    from .config import ImageConfig

    train_set = MaskImageDataset(train_frame, ImageConfig(), train=True)
    val_set = MaskImageDataset(val_frame, ImageConfig(), train=False)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    device = select_device(config.device)
    model = _build_model(config.model_name, config.variant, len(labels), config.pretrained).to(device)
    class_counts = np.bincount(train_frame["label_id"].to_numpy(), minlength=len(labels)).astype(np.float32)
    class_weights = class_counts.sum() / np.maximum(class_counts * len(labels), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = _optimizer(model, config)
    scheduler = _scheduler(optimizer, config)

    run_name = f"{config.model_name}_{config.variant}_seed{config.seed}"
    run_dir = _run_dir(results_dir, config.model_name, config.variant, config.seed)
    checkpoint_path = run_dir / "checkpoint.pt"
    history: list[dict[str, object]] = []
    best_accuracy = -1.0
    best_payload: dict[str, object] = {}
    epochs_without_improvement = 0
    for epoch in range(1, config.epochs + 1):
        train_loss, train_true, train_pred = _run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_true, val_pred = _run_epoch(model, val_loader, criterion, None, device, False)
        train_accuracy = float(np.mean(np.asarray(train_true) == np.asarray(train_pred))) if train_true else 0.0
        val_metrics = compute_metrics(val_true, val_pred, labels)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_precision_macro": val_metrics["precision_macro"],
            "val_recall_macro": val_metrics["recall_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
        }
        history.append(row)
        print(
            f"epoch {epoch:02d} | train_loss={train_loss:.4f} | train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"val_precision={val_metrics['precision_macro']:.4f} | val_recall={val_metrics['recall_macro']:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        current_accuracy = float(val_metrics["accuracy"])
        if current_accuracy > best_accuracy:
            best_accuracy = float(val_metrics["accuracy"])
            epochs_without_improvement = 0
            best_payload = {
                "model_name": config.model_name,
                "variant": config.variant,
                "seed": config.seed,
                "epoch": epoch,
                "split": "val",
                **val_metrics,
            }
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": config.model_name,
                    "variant": config.variant,
                    "labels": labels,
                    "config": asdict(config),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if config.early_stopping_patience > 0 and epochs_without_improvement >= config.early_stopping_patience:
            print(
                f"early stopping at epoch {epoch}: validation accuracy did not improve for "
                f"{config.early_stopping_patience} epochs"
            )
            break

    save_json(run_dir / "history.json", {"history": history})
    save_json(run_dir / "val_metrics.json", best_payload)
    save_history_plots(history, run_dir / "plots", run_name)
    return best_payload


def evaluate_model(
    processed_dir: Path,
    results_dir: Path,
    model_name: str,
    variant: str = "baseline",
    batch_size: int = 32,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, object]:
    _require_torch()
    labels = load_labels(processed_dir)
    frame = load_frame(processed_dir, "test")
    from .config import ImageConfig

    dataset = MaskImageDataset(frame, ImageConfig(), train=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    run_name = f"{model_name}_{variant}_seed{seed}"
    run_dir = _run_dir(results_dir, model_name, variant, seed)
    checkpoint_path = run_dir / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    device = select_device(device_name)
    model = _build_model(model_name, variant, len(labels)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    criterion = nn.CrossEntropyLoss()
    test_loss, y_true, y_pred = _run_epoch(model, loader, criterion, None, device, False)
    metrics = compute_metrics(y_true, y_pred, labels)
    payload = {
        "model_name": model_name,
        "variant": variant,
        "seed": seed,
        "split": "test",
        "loss": test_loss,
        "num_test_images": len(y_true),
        **metrics,
    }
    save_json(run_dir / "test_metrics.json", payload)
    save_confusion_matrix(
        y_true,
        y_pred,
        labels,
        run_dir / "confusion_matrix.csv",
        run_dir / "plots" / "confusion_matrix.png",
        title=f"Confusion matrix: {model_name} ({variant})",
    )
    return payload

