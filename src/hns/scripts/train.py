from __future__ import annotations

import argparse
from pathlib import Path

from ..config import MODEL_NAMES, MODEL_VARIANTS, ProjectPaths, TrainingConfig


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one HNS terrain model.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--model-name", choices=MODEL_NAMES, default="cnn")
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default="medium")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=["adamw", "adam", "sgd"], default="adamw")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root=root)
    config = TrainingConfig(
        model_name=args.model_name,
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    try:
        from ..engine import train_model
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing dependency '{exc.name}'. Install the project dependencies with: pip install -e ."
        ) from exc
    metrics = train_model(args.processed_dir or paths.data_processed, args.results_dir or paths.results, config)
    print(f"Best validation metrics: {metrics}")


if __name__ == "__main__":
    main()
