from __future__ import annotations

import argparse
from pathlib import Path

from ..config import AssignmentConfig, ProjectPaths
from ..data import save_processed_data


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare HNS terrain classification windows.")
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root=root)
    config = AssignmentConfig()
    config.split.seed = args.seed
    raw_root = args.raw_root or paths.data_raw
    output_dir = args.output_dir or paths.data_processed
    summary = save_processed_data(raw_root, output_dir, config)
    print(f"Prepared data in {output_dir}")
    print(f"Labels: {', '.join(summary['labels'])}")
    print(f"Splits: {summary['splits']}")


if __name__ == "__main__":
    main()

