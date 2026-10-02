from __future__ import annotations

import argparse

from src.config import load_config
from src.data import create_stratified_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a stratified 80/10/10 split.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--raw-data-dir", default=None)
    parser.add_argument("--output-csv", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    data = config["data"]

    split_frame = create_stratified_split(
        raw_data_dir=args.raw_data_dir or paths["raw_data_dir"],
        output_csv=args.output_csv or paths["splits_csv"],
        train_ratio=data["train_ratio"],
        val_ratio=data["val_ratio"],
        test_ratio=data["test_ratio"],
        seed=data["split_seed"],
    )

    summary = split_frame.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(summary)
    print(f"\nSaved split to {args.output_csv or paths['splits_csv']}")


if __name__ == "__main__":
    main()

