"""Custom PyTorch Lightning callbacks used across the project."""
from __future__ import annotations

from pytorch_lightning.callbacks import Callback


class MetricsCallback(Callback):
    """Collect metrics for post-training analysis."""

    # TODO: implement logging hooks


class CheckpointCallback(Callback):
    """Manage model checkpointing strategy."""

    # TODO: wrap ModelCheckpoint with project defaults


class LearningRateMonitor(Callback):
    """Track learning rates during training."""

    # TODO: extend Lightning's LearningRateMonitor as needed
