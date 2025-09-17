# Goldenberry MobileViT Project

End-to-end pipeline for building an IJCV-ready goldenberry ripeness classifier using MobileViT. The system covers compliant web data acquisition, manual labeling, reproducible training, deployment to Android-class hardware, and publication-grade documentation.

## Objectives
- Class-balanced F1 ≥ 0.90 on held-out test set.
- On-device inference latency ≤ 120 ms on mid-tier Android CPU (INT8/Tensor acceleration when available).
- Model artifact ≤ 40 MB and TorchScript/ONNX exportable.
- Full reproducibility per IJCV guidelines with auditable data permissions.

## Repository Structure
- `configs/` — YAML specs for data sources, augmentations, and training experiments.
- `data/` — DVC-tracked datasets (raw/interim/processed) plus metadata logs.
- `docs/` — Permission logs, IJCV paper outline, architecture notes, and compliance artifacts.
- `experiments/` — Notebooks, sweeps, and consolidated results.
- `reports/` — Figures, tables, and final paper exports.
- `scripts/` — CLI utilities for scraping, training, evaluation, and documentation builds.
- `src/goldenberry/` — Python package with data loaders, models, pipelines, and utilities.
- `tests/` — Unit/integration tests executed via Nox and GitHub Actions.

## Getting Started
```bash
# Install dependencies (requires Poetry)
poetry install --with dev

# Activate the environment
poetry shell

# Run linters and tests
nox -s lint
nox -s tests
```

## Data Compliance Workflow
- All web sources documented in `data/metadata/source_registry.csv`.
- Permission requests tracked in `docs/permissions/permission_requests.csv` with correspondence stored per source.
- Only approved assets move into `data/raw/` and subsequent splits; audit events logged in `data/metadata/audit_log.csv`.

## Training & Evaluation (roadmap)
- MobileViT fine-tuning orchestrated via `scripts/training/train_mobilevit.py` using configs under `configs/train/`.
- Evaluation suite will output confusion matrices, calibration plots, robustness probes, and latency benchmarks.
- Experiment tracking handled by Weights & Biases with Azure Blob Storage for artifacts.

## Deployment Targets
- TorchScript and ONNX exports validated with on-device benchmarks.
- FastAPI inference service containerized for Azure Container Apps.
- Static web demo (Azure Static Web Apps) showcasing live predictions, Grad-CAMs, and dataset explorer.

## Documentation & Publication
- IJCV manuscript outline lives in `docs/journal/ijcv_outline.md`.
- Reproducibility checklist maintained in `docs/journal/reproducibility_checklist.md`.
- Data and model cards will be versioned under `reports/`.

## Azure Resource Plan
- **Storage**: Azure Blob Storage (hot tier for active data, cool tier for archive).
- **Compute**: Azure ML compute clusters (NC-series GPUs) for training, Azure Functions for automation.
- **Apps**: Label Studio + FastAPI hosted via Azure Container Apps; web demo via Azure Static Web Apps.

## Next Steps
1. Populate source registry and start permission outreach.
2. Implement scraping workers with throttling, hashing, and metadata capture.
3. Build full Lightning data/model modules and training pipeline with MobileViT backbones.
4. Conduct ablation and robustness studies for IJCV submission.
