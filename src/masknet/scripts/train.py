from __future__ import annotations

import argparse
from pathlib import Path

from ..config import ProjectPaths, TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one mask-classification model.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--model-name", choices=["cnn", "vit", "hybrid"], default="cnn")
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet weights for the CNN backbone; may download weights on first use.",
    )
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    args = parser.parse_args()

    from ..engine import train_model

    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root)
    config = TrainingConfig(
        model_name=args.model_name,
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        min_learning_rate=args.min_learning_rate,
        early_stopping_patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        pretrained=args.pretrained,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    result = train_model(args.processed_dir or paths.data_processed, args.results_dir or paths.results, config)
    print(result)


if __name__ == "__main__":
    main()

