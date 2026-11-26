from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..config import ProjectPaths, TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repeated experiments for all selected model families.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="+", choices=["cnn", "vit", "hybrid"], default=["cnn", "vit", "hybrid"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from ..engine import evaluate_model, train_model

    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root)
    processed_dir = args.processed_dir or paths.data_processed
    results_dir = args.results_dir or paths.results
    rows: list[dict[str, object]] = []
    for model_name in args.models:
        for repeat in range(args.repeats):
            seed = 42 + repeat
            config = TrainingConfig(
                model_name=model_name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                warmup_epochs=args.warmup_epochs,
                min_learning_rate=args.min_learning_rate,
                early_stopping_patience=args.patience,
                seed=seed,
                device=args.device,
            )
            validation = train_model(processed_dir, results_dir, config)
            test = evaluate_model(
                processed_dir,
                results_dir,
                model_name,
                config.variant,
                args.batch_size,
                args.device,
                seed=seed,
            )
            rows.append(
                {
                    "model_name": model_name,
                    "repeat": repeat + 1,
                    "seed": seed,
                    "val_accuracy": validation.get("accuracy"),
                    "val_precision_macro": validation.get("precision_macro"),
                    "val_recall_macro": validation.get("recall_macro"),
                    "test_accuracy": test.get("accuracy"),
                    "test_precision_macro": test.get("precision_macro"),
                    "test_recall_macro": test.get("recall_macro"),
                }
            )
    frame = pd.DataFrame(rows)
    output = results_dir / "metrics"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "experiment_repeats.csv", index=False)
    if not frame.empty:
        frame.groupby("model_name").agg(["mean", "std", "min", "max"]).to_csv(output / "experiment_summary.csv")
    print(f"Saved experiment results to {output}")


if __name__ == "__main__":
    main()

