from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray, labels: list[str]) -> dict[str, object]:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": report,
    }


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_confusion_matrix(y_true, y_pred, labels: list[str], csv_path: Path, png_path: Path, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [",".join(["true\\pred", *labels])]
    rows.extend(",".join([label, *map(str, row)]) for label, row in zip(labels, matrix.tolist()))
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(int(matrix[row, column])), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(png_path, dpi=160)
    plt.close(figure)


def save_history_plots(history: list[dict[str, object]], plots_dir: Path, run_name: str) -> None:
    if not history:
        return
    plots_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    for metric, filename, title in (
        ("loss", "loss", "Training and validation loss"),
        ("accuracy", "accuracy", "Training and validation accuracy"),
    ):
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], label="train")
        axis.plot(epochs, [row[f"val_{metric}"] for row in history], label="validation")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric.capitalize())
        axis.set_title(title)
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(plots_dir / f"{run_name}_{filename}.png", dpi=160)
        plt.close(figure)

