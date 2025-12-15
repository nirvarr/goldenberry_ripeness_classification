"""LightningDataModule for goldenberry dataset preparation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
import yaml
from PIL import Image
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GoldenberryDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset backed by metadata CSV files.

    Each CSV row must contain `filepath` and `label` columns. File paths can be absolute
    or relative to the CSV parent directory.
    """

    def __init__(
        self,
        metadata_path: Path,
        transform: Callable[[dict[str, Any]], dict[str, torch.Tensor]] | Callable[[Image.Image], torch.Tensor],
        class_to_idx: dict[str, int],
    ) -> None:
        super().__init__()
        self.metadata_path = metadata_path
        self.df = pd.read_csv(metadata_path)
        if not {"filepath", "label"}.issubset(self.df.columns):
            raise ValueError("Metadata CSV must contain 'filepath' and 'label' columns")
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[index]
        image_path = Path(row["filepath"])
        if not image_path.is_absolute():
            image_path = self.metadata_path.parent / image_path
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        target = self.class_to_idx[str(row["label"])]
        image_tensor = self.transform(image)
        return image_tensor, target


def _resolve_transform_pipeline(aug_path: Path | None, split: str, image_size: int) -> Callable[[Image.Image], torch.Tensor]:
    """Create a torchvision transform pipeline from YAML or sensible defaults."""

    if aug_path is None:
        steps: list[transforms.Compose | transforms.Normalize | transforms.ToTensor | transforms.Resize] = [
            transforms.Resize((image_size, image_size)),
        ]
    else:
        with aug_path.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)
        if split not in cfg:
            raise ValueError(f"Augmentation config missing split '{split}'")
        steps = []
        for item in cfg[split]:
            name = item["name"]
            params = item.get("params", {})
            transform_cls = getattr(transforms, name)
            steps.append(transform_cls(**params))

    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


class GoldenberryDataModule(LightningDataModule):
    """DataModule that reads metadata CSVs and applies augmentations."""

    def __init__(
        self,
        train_metadata: Path | str,
        val_metadata: Path | str,
        test_metadata: Path | str,
        image_size: int = 256,
        batch_size: int = 32,
        num_workers: int = 4,
        augmentations: Path | None = None,
    ) -> None:
        super().__init__()
        self.train_metadata = Path(train_metadata)
        self.val_metadata = Path(val_metadata)
        self.test_metadata = Path(test_metadata)
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augmentations = Path(augmentations) if augmentations is not None else None

        self.train_set: GoldenberryDataset | None = None
        self.val_set: GoldenberryDataset | None = None
        self.test_set: GoldenberryDataset | None = None
        self.class_to_idx: dict[str, int] | None = None

    @classmethod
    def from_metadata(cls, metadata_dir: Path, **kwargs: Any) -> "GoldenberryDataModule":
        return cls(
            train_metadata=metadata_dir / "train.csv",
            val_metadata=metadata_dir / "val.csv",
            test_metadata=metadata_dir / "test.csv",
            **kwargs,
        )

    def setup(self, stage: str | None = None) -> None:  # noqa: ARG002
        train_df = pd.read_csv(self.train_metadata)
        labels = sorted(train_df["label"].unique())
        self.class_to_idx = {label: idx for idx, label in enumerate(labels)}

        train_transform = _resolve_transform_pipeline(self.augmentations, "train", self.image_size)
        eval_transform = _resolve_transform_pipeline(self.augmentations, "val", self.image_size)

        self.train_set = GoldenberryDataset(
            metadata_path=self.train_metadata,
            transform=train_transform,
            class_to_idx=self.class_to_idx,
        )
        self.val_set = GoldenberryDataset(
            metadata_path=self.val_metadata,
            transform=eval_transform,
            class_to_idx=self.class_to_idx,
        )
        self.test_set = GoldenberryDataset(
            metadata_path=self.test_metadata,
            transform=eval_transform,
            class_to_idx=self.class_to_idx,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_set is None:
            raise RuntimeError("DataModule has not been set up")
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_set is None:
            raise RuntimeError("DataModule has not been set up")
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_set is None:
            raise RuntimeError("DataModule has not been set up")
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
