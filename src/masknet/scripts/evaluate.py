from __future__ import annotations

import argparse
from pathlib import Path

from ..config import ProjectPaths


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a mask-classification model on the test split.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--model-name", choices=["cnn", "vit", "hybrid"], required=True)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from ..engine import evaluate_model

    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root)
    result = evaluate_model(
        args.processed_dir or paths.data_processed,
        args.results_dir or paths.results,
        args.model_name,
        args.variant,
        args.batch_size,
        args.device,
        args.seed,
    )
    print(result)


if __name__ == "__main__":
    main()

