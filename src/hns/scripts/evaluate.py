from __future__ import annotations

import argparse
from pathlib import Path

from ..config import MODEL_NAMES, MODEL_VARIANTS, ProjectPaths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one HNS terrain model on the test split.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--model-name", choices=MODEL_NAMES, default="cnn")
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default="medium")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-test-samples", type=int, default=0)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root=root)
    try:
        from ..engine import evaluate_model
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing dependency '{exc.name}'. Install the project dependencies with: pip install -e ."
        ) from exc
    metrics = evaluate_model(
        args.processed_dir or paths.data_processed,
        args.results_dir or paths.results,
        args.model_name,
        args.variant,
        args.batch_size,
        args.device,
        args.max_test_samples,
    )
    print(f"Test metrics: {metrics}")


if __name__ == "__main__":
    main()
