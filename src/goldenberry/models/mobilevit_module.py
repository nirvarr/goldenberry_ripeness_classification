"""LightningModule wrapper around MobileViT backbones."""
from __future__ import annotations

from typing import Any

import torch
from pytorch_lightning import LightningModule


class MobileViTModule(LightningModule):
    """Scaffold LightningModule for MobileViT-based classification."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = None  # Will hold the actual MobileViT network

    def forward(self, batch: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if self.model is None:
            raise RuntimeError("Model has not been initialized")
        return self.model(batch)

    def training_step(self, batch: Any, batch_idx: int):  # noqa: ANN401
        raise NotImplementedError

    def validation_step(self, batch: Any, batch_idx: int):  # noqa: ANN401
        raise NotImplementedError

    def test_step(self, batch: Any, batch_idx: int):  # noqa: ANN401
        raise NotImplementedError

    def configure_optimizers(self):
        raise NotImplementedError
