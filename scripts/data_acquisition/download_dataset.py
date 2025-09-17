"""CLI for orchestrating web scraping and dataset synchronization."""
from __future__ import annotations

import argparse
from pathlib import Path

from goldenberry.pipelines.web_scraping import WebScrapingPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and sync the goldenberry dataset")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration describing sources and permissions",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
        help="Directory where newly collected assets will be stored",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = WebScrapingPipeline.from_config(args.config)
    pipeline.run(output_dir=args.output)


if __name__ == "__main__":
    main()
