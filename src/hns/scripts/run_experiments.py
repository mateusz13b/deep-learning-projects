from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..config import ExperimentConfig, MODEL_NAMES, MODEL_VARIANTS, ProjectPaths, TrainingConfig


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run repeated HNS model experiments.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default="medium")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root=root)
    processed_dir = args.processed_dir or paths.data_processed
    results_dir = args.results_dir or paths.results
    exp = ExperimentConfig()
    rows: list[dict[str, object]] = []
    try:
        from ..engine import evaluate_model, train_model
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing dependency '{exc.name}'. Install the project dependencies with: pip install -e ."
        ) from exc

    for model_name in args.models:
        for seed in exp.seeds[: exp.repeats]:
            config = TrainingConfig(
                model_name=model_name,
                variant=args.variant,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                seed=seed,
                device=args.device,
            )
            val_metrics = train_model(processed_dir, results_dir, config)
            test_metrics = evaluate_model(processed_dir, results_dir, model_name, args.variant, args.batch_size, args.device)
            rows.append(
                {
                    "model_name": model_name,
                    "variant": args.variant,
                    "seed": seed,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "test_accuracy": test_metrics["accuracy"],
                    "test_precision": test_metrics["precision"],
                    "test_recall": test_metrics["recall"],
                }
            )

    frame = pd.DataFrame(rows)
    out = results_dir / "metrics" / "experiment_repeats.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = frame.groupby(["model_name", "variant"]).agg(["min", "max", "mean"])
    summary.to_csv(results_dir / "metrics" / "experiment_summary.csv")
    print(f"Saved repeated experiment rows to {out}")
    print(summary)


if __name__ == "__main__":
    main()
