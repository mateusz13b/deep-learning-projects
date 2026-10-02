from __future__ import annotations

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score


def compute_required_metrics(y_true: np.ndarray | list[int], y_pred: np.ndarray | list[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_confusion_matrix(y_true: list[int], y_pred: list[int], labels: list[str], csv_path: Path, png_path: Path, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [",".join(["label", *labels])]
    for label, values in zip(labels, matrix.tolist()):
        rows.append(",".join([label, *[str(int(value)) for value in values]]))
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(int(matrix[row, col])), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def save_history_plots(history_path: Path, plots_dir: Path, model_name: str, variant: str) -> list[Path]:
    if not history_path.exists():
        return []

    payload = json.loads(history_path.read_text(encoding="utf-8"))
    history = payload.get("history", payload if isinstance(payload, list) else [])
    if not history:
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    saved: list[Path] = []

    if all("train_loss" in row for row in history):
        train_loss = [float(row["train_loss"]) for row in history]
        has_val_loss = all("val_loss" in row for row in history)
        loss_path = plots_dir / f"{model_name}_{variant}_loss.png"
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, train_loss, marker="o", linewidth=1.5, label="train loss")
        if has_val_loss:
            val_loss = [float(row["val_loss"]) for row in history]
            ax.plot(epochs, val_loss, marker="o", linewidth=1.5, label="validation loss")
        ax.set_title(f"Loss over epochs: {model_name} {variant}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(loss_path, dpi=150)
        plt.close(fig)
        saved.append(loss_path)

    val_accuracy_key = "val_accuracy" if "val_accuracy" in history[0] else "accuracy"
    has_val_accuracy = all(val_accuracy_key in row for row in history)
    has_train_accuracy = all("train_accuracy" in row for row in history)
    if has_val_accuracy or has_train_accuracy:
        accuracy_path = plots_dir / f"{model_name}_{variant}_accuracy.png"
        fig, ax = plt.subplots(figsize=(7, 4))
        if has_train_accuracy:
            train_accuracy = [float(row["train_accuracy"]) for row in history]
            ax.plot(epochs, train_accuracy, marker="o", linewidth=1.5, label="train accuracy")
        if has_val_accuracy:
            val_accuracy = [float(row[val_accuracy_key]) for row in history]
            ax.plot(epochs, val_accuracy, marker="o", linewidth=1.5, label="validation accuracy")
        ax.set_title(f"Accuracy over epochs: {model_name} {variant}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(accuracy_path, dpi=150)
        plt.close(fig)
        saved.append(accuracy_path)

    return saved


def save_learning_curve_plots(
    history: list[dict[str, float]],
    plots_dir: Path,
    model_name: str,
    variant: str,
    x_key: str = "epoch",
    x_label: str = "Epoch",
) -> list[Path]:
    if not history:
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    x_values = [float(row[x_key]) for row in history]
    saved: list[Path] = []

    if all("train_loss" in row and "val_loss" in row for row in history):
        loss_path = plots_dir / f"{model_name}_{variant}_loss.png"
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(x_values, [float(row["train_loss"]) for row in history], marker="o", linewidth=1.5, label="train loss")
        ax.plot(x_values, [float(row["val_loss"]) for row in history], marker="o", linewidth=1.5, label="validation loss")
        ax.set_title(f"Loss: {model_name} {variant}")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(loss_path, dpi=150)
        plt.close(fig)
        saved.append(loss_path)

    if all("train_accuracy" in row and "val_accuracy" in row for row in history):
        accuracy_path = plots_dir / f"{model_name}_{variant}_accuracy.png"
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(
            x_values,
            [float(row["train_accuracy"]) for row in history],
            marker="o",
            linewidth=1.5,
            label="train accuracy",
        )
        ax.plot(
            x_values,
            [float(row["val_accuracy"]) for row in history],
            marker="o",
            linewidth=1.5,
            label="validation accuracy",
        )
        ax.set_title(f"Accuracy: {model_name} {variant}")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(accuracy_path, dpi=150)
        plt.close(fig)
        saved.append(accuracy_path)

    return saved
