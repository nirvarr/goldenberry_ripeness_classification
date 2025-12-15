"""Training pipeline for the MobileViT classifier."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import WandbLogger

from goldenberry.utils.callbacks import CheckpointCallback, LearningRateMonitor, MetricsCallback


def _import_from_string(path: str):
    module_path, attr = path.rsplit(".", 1)
    module = __import__(module_path, fromlist=[attr])
    return getattr(module, attr)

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

        """
        seed_everything(self.seed, workers=True)

        data_cfg = self.config["data"]
        module_cfg = self.config["model"]
        trainer_cfg = self.config["trainer"]
        logging_cfg = self.config.get("logging", {})

        datamodule_cls = _import_from_string(data_cfg["datamodule"])
        datamodule = datamodule_cls(**data_cfg["params"])

        model_cls = _import_from_string(module_cfg["module"])
        model = model_cls(**module_cfg["params"])

        callbacks = [MetricsCallback(), CheckpointCallback(), LearningRateMonitor()]
        trainer = Trainer(
            callbacks=callbacks,
            max_epochs=trainer_cfg.get("max_epochs", 20),
            accelerator=trainer_cfg.get("accelerator", "auto"),
            devices=trainer_cfg.get("devices", "auto"),
            precision=trainer_cfg.get("precision", 32),
            gradient_clip_val=trainer_cfg.get("gradient_clip_val", 1.0),
            log_every_n_steps=trainer_cfg.get("log_every_n_steps", 10),
            logger=self._build_logger(logging_cfg),
        )

        trainer.fit(model=model, datamodule=datamodule)
        trainer.test(model=model, datamodule=datamodule, ckpt_path="best")

    def _build_logger(self, logging_cfg: dict[str, Any]):
        if logging_cfg.get("tracker") == "wandb":
            return WandbLogger(
                project=logging_cfg.get("project", "goldenberry-mobilevit"),
                entity=logging_cfg.get("entity"),
                offline=logging_cfg.get("offline", False),
            )
        return True
