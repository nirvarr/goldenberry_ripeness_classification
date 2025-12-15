from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import pytest
from PIL import Image

from goldenberry.datalib.datamodule import GoldenberryDataModule


def _write_metadata(csv_path: Path, rows: Iterable[tuple[Path, str]]) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filepath", "label"])
        for path, label in rows:
            writer.writerow([path.relative_to(csv_path.parent), label])


def _create_dummy_image(path: Path) -> None:
    array = (np.random.rand(32, 32, 3) * 255).astype("uint8")
    Image.fromarray(array).save(path)


@pytest.fixture()
def metadata_dir(tmp_path: Path) -> Path:
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    (tmp_path / "test").mkdir()

    train_rows = []
    val_rows = []
    test_rows = []
    for split_name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        for idx, label in enumerate(["ripe", "unripe"]):
            image_path = tmp_path / split_name / f"{label}_{idx}.jpg"
            _create_dummy_image(image_path)
            rows.append((image_path, label))

    _write_metadata(tmp_path / "train.csv", train_rows)
    _write_metadata(tmp_path / "val.csv", val_rows)
    _write_metadata(tmp_path / "test.csv", test_rows)
    return tmp_path


def test_datamodule_builds_dataloaders(metadata_dir: Path) -> None:
    datamodule = GoldenberryDataModule(
        train_metadata=metadata_dir / "train.csv",
        val_metadata=metadata_dir / "val.csv",
        test_metadata=metadata_dir / "test.csv",
        image_size=64,
        batch_size=2,
        num_workers=0,
        augmentations=None,
    )
    datamodule.setup()

    assert datamodule.train_set is not None
    assert datamodule.class_to_idx == {"ripe": 0, "unripe": 1}

    batch = next(iter(datamodule.train_dataloader()))
    images, labels = batch
    assert images.shape[1:] == (3, 64, 64)
    assert set(labels.tolist()) == {0, 1}
