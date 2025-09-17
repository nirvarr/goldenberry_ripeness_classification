"""Training entrypoint for the MobileViT goldenberry classifier."""
from __future__ import annotations

import argparse
from pathlib import Path

from goldenberry.pipelines.training import TrainingPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MobileViT classifier")
    parser.add_argument("--config", type=Path, required=True, help="Training configuration file")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = TrainingPipeline.from_config(path=args.config, seed=args.seed)
    pipeline.run()


if __name__ == "__main__":
    main()
