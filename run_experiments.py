from __future__ import annotations

import argparse
import subprocess
import sys

from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all configured model/seed trainings.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    for model_name in config["experiments"]["models"]:
        for seed in config["experiments"]["seeds"]:
            command = [
                sys.executable,
                "train.py",
                "--config",
                args.config,
                "--model-name",
                model_name,
                "--seed",
                str(seed),
            ]
            if args.epochs is not None:
                command.extend(["--epochs", str(args.epochs)])
            print("Running:", " ".join(command))
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
