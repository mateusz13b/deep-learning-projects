from __future__ import annotations

import argparse
from pathlib import Path

from ..config import ProjectConfig, ProjectPaths
from ..data import prepare_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a grouped 70/15/15 mask dataset split.")
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[3]
    paths = ProjectPaths(root)
    config = ProjectConfig()
    config.split.seed = args.seed
    summary = prepare_data(args.raw_root or paths.data_raw, args.output_dir or paths.data_processed, config)
    print(f"Prepared {summary['total_images']} images.")
    print(f"Source IDs: {summary['total_source_ids']}")
    for split, values in summary["splits"].items():
        print(f"{split}: {values}")


if __name__ == "__main__":
    main()

