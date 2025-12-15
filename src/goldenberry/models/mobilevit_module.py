"""LightningModule wrapper around MobileViT backbones."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
import timm


class MobileViTModule(LightningModule):
    """Scaffold LightningModule for MobileViT-based classification."""

    def __init__(
        self,
        backbone: str = "mobilevit_s",
        num_classes: int = 2,
        pretrained: bool = True,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        class_weights: list[float] | str | None = None,
        **_: Any,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=3,
        )
        self.class_weights = (
            None
            if class_weights in {None, "auto"}
            else torch.tensor(class_weights, dtype=torch.float)
        )
        self.class_weights_mode = class_weights
        self.lr = lr
        self.weight_decay = weight_decay

        self.train_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_f1 = MulticlassF1Score(num_classes=num_classes)
        self.test_acc = MulticlassAccuracy(num_classes=num_classes)
        self.test_f1 = MulticlassF1Score(num_classes=num_classes)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.model(batch)

    def setup(self, stage: str) -> None:  # noqa: ARG002
        if self.class_weights_mode == "auto" and self.class_weights is None:
            datamodule = getattr(self.trainer, "datamodule", None)
            if datamodule is None or getattr(datamodule, "train_set", None) is None:
                return
            label_indices = datamodule.train_set.df["label"].map(datamodule.class_to_idx).tolist()  # type: ignore[arg-type]
            labels = torch.tensor(label_indices, dtype=torch.long)
            class_counts = torch.bincount(labels, minlength=self.hparams.num_classes)
            weights = 1.0 / torch.clamp(class_counts.float(), min=1.0)
            weights = weights / weights.sum() * self.hparams.num_classes
            self.class_weights = weights.to(self.device)
        elif self.class_weights is not None:
            self.class_weights = self.class_weights.to(self.device)

    def training_step(self, batch: Any, batch_idx: int):  # noqa: ANN401
        images, targets = batch
        logits = self(images)
        loss = F.cross_entropy(logits, targets, weight=self.class_weights)
        preds = torch.argmax(logits, dim=1)
        acc = self.train_acc(preds, targets)
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int):  # noqa: ANN401
        images, targets = batch
        logits = self(images)
        loss = F.cross_entropy(logits, targets, weight=self.class_weights)
        preds = torch.argmax(logits, dim=1)
        self.val_acc(preds, targets)
        self.val_f1(preds, targets)
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.log("val/acc", self.val_acc, prog_bar=True, sync_dist=True)
        self.log("val/f1", self.val_f1, prog_bar=True, sync_dist=True)

    def test_step(self, batch: Any, batch_idx: int):  # noqa: ANN401
        images, targets = batch
        logits = self(images)
        loss = F.cross_entropy(logits, targets, weight=self.class_weights)
        preds = torch.argmax(logits, dim=1)
        self.test_acc(preds, targets)
        self.test_f1(preds, targets)
        self.log("test/loss", loss, prog_bar=True)
        self.log("test/acc", self.test_acc, prog_bar=True)
        self.log("test/f1", self.test_f1, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val/loss",
            },
        }
