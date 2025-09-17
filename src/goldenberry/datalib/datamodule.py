"""LightningDataModule for goldenberry dataset preparation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pytorch_lightning import LightningDataModule


class GoldenberryDataModule(LightningDataModule):
    """Placeholder datamodule definition.

    The full implementation will load metadata CSV files, build datasets with augmentations,
    and expose DataLoader objects for training, validation, and testing phases.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.kwargs = kwargs

    @classmethod
    def from_metadata(cls, metadata_dir: Path, **kwargs: Any) -> "GoldenberryDataModule":
        return cls(metadata_dir=metadata_dir, **kwargs)

    def setup(self, stage: str | None = None) -> None:  # noqa: ARG002
        raise NotImplementedError("DataModule setup not yet implemented")

    def train_dataloader(self):  # type: ignore[override]
        raise NotImplementedError

    def val_dataloader(self):  # type: ignore[override]
        raise NotImplementedError

    def test_dataloader(self):  # type: ignore[override]
        raise NotImplementedError
