"""Training pipeline for the MobileViT classifier."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml


@dataclasses.dataclass(slots=True)
class TrainingPipeline:
    """Orchestrate dataset loading, model training, and evaluation."""

    config: dict[str, Any]
    seed: int

    @classmethod
    def from_config(cls, path: Path, seed: int) -> "TrainingPipeline":
        with path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        return cls(config=config, seed=seed)

    def run(self) -> None:
        """Execute the training workflow.

        TODO: instantiate LightningDataModule, MobileViT module, trainer, and evaluation callbacks.
        """
        raise NotImplementedError("Training pipeline not yet implemented")
