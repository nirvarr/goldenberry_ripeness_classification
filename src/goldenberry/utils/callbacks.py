"""Custom PyTorch Lightning callbacks used across the project."""
from __future__ import annotations

from typing import Any, Dict

from pytorch_lightning.callbacks import Callback, LearningRateMonitor as _LRMonitor
from pytorch_lightning.callbacks import ModelCheckpoint


class MetricsCallback(Callback):
    """Collect metrics for post-training analysis."""

    def __init__(self) -> None:
        super().__init__()
        self.metrics: list[Dict[str, Any]] = []

    def on_validation_epoch_end(self, trainer, pl_module) -> None:  # type: ignore[override]
        self.metrics.append({k: v.item() if hasattr(v, "item") else v for k, v in trainer.callback_metrics.items()})


class CheckpointCallback(Callback):
    """Manage model checkpointing strategy."""

    def __init__(self, monitor: str = "val/f1", mode: str = "max", k: int = 3) -> None:
        super().__init__()
        self.checkpoint = ModelCheckpoint(
            save_top_k=k,
            monitor=monitor,
            mode=mode,
            filename="mobilevit-{epoch:02d}-{val_f1:.3f}",
            auto_insert_metric_name=False,
        )

    def __getattr__(self, name: str):
        # Proxy unknown attributes to the underlying ModelCheckpoint
        if name.startswith("on_") or name in {"state_dict", "load_state_dict", "best_model_path", "best_model_score"}:
            return getattr(self.checkpoint, name)
        raise AttributeError(name)


class LearningRateMonitor(_LRMonitor):
    """Track learning rates during training."""

    def __init__(self) -> None:
        super().__init__(logging_interval="step")
