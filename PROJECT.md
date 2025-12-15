# Goldenberry Ripeness Classification with MobileViT

This document provides a publication-grade overview of the MobileViT pipeline for separating **ripe** and **unripe** goldenberries using a 500/500 image dataset. The intent is to align the implementation with Q1 journal expectations: reproducibility, clear governance, and deployable artifacts.

## Dataset specification
- **Scale**: 1,000 images (500 ripe, 500 unripe) at ≥512 px on the short side.
- **Format**: RGB JPEG/PNG, file paths tracked in `data/metadata/{train,val,test}.csv` with columns `filepath,label`.
- **Splits**: 70/15/15 stratified split recommended; class balance verified in metadata.
- **Governance**: Update `docs/permissions/permission_requests.csv` for each source and keep signed approvals alongside raw assets.

## Training recipe
1. Install dependencies: `poetry install --with dev`.
2. Prepare metadata CSVs under `data/metadata/` and copy/convert images into the referenced directories.
3. Review/adjust augmentations in `configs/augmentations/baseline.yaml` (default: resized crops, flips, color jitter, blur).
4. Launch training:
   ```bash
   poetry run python scripts/training/train_mobilevit.py --config configs/train/baseline.yaml --seed 42
   ```
5. Metrics and checkpoints are stored under `experiments/runs/mobilevit_baseline` (W&B logging if credentials are set).

## Model architecture
- **Backbone**: `mobilevit_s` (timm) initialized with ImageNet weights.
- **Head**: 2-class linear classifier with cross-entropy loss and optional class-balanced weights (`class_weights: auto`).
- **Optimization**: AdamW (lr=3e-4, weight_decay=1e-4), cosine annealing LR schedule, gradient clipping at 1.0.
- **Metrics**: Accuracy and macro F1 for validation/testing; checkpoint selection on validation F1.

## Reproducibility and reporting
- Deterministic seeds (`seed_everything`) applied across data loading and model layers.
- Training/eval configuration versioned in YAML; code paths resolved dynamically to avoid drift.
- Unit tests cover datamodule construction and MobileViT forward pass for sanity.

## Deployment notes
- Export TorchScript/ONNX from the trained LightningModule for Android CPU/NNAPI benchmarking.
- Target on-device latency: **≤120 ms** on mid-tier hardware with INT8 acceleration where available.
- For explainability, plan Grad-CAM overlays on misclassified samples in `reports/`.
