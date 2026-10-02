from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize test metrics across seeds.")
    parser.add_argument("--config", default="configs/base.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(config["paths"]["output_dir"])

    rows = []
    for metrics_path in output_dir.glob("runs/*/seed_*/test_metrics.json"):
        with open(metrics_path, "r", encoding="utf-8") as stream:
            metrics = json.load(stream)
        rows.append(
            {
                "model_name": metrics_path.parts[-3],
                "seed": metrics_path.parts[-2].replace("seed_", ""),
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "precision_weighted": metrics["precision_weighted"],
                "recall_weighted": metrics["recall_weighted"],
                "f1_weighted": metrics["f1_weighted"],
            }
        )

    if not rows:
        raise FileNotFoundError("No test_metrics.json files found. Run test.py first.")

    frame = pd.DataFrame(rows)
    raw_path = output_dir / "tables" / "all_test_metrics.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_path, index=False)

    summary = frame.groupby("model_name").agg(["mean", "std"])
    summary_path = output_dir / "tables" / "summary_mean_std.csv"
    summary.to_csv(summary_path)

    print(summary)
    print(f"\nSaved raw metrics to {raw_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()

