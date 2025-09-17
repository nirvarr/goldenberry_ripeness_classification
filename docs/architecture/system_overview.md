# System Overview

```
┌───────────────────────────────────────────────────────────────────────┐
│                        Data Acquisition Layer                         │
│  Source registry ──► Permission workflow ──► Scraping pipelines       │
└───────────────────────────────────────────────────────────────────────┘
            │                                        │
            ▼                                        ▼
┌──────────────────────┐                     ┌───────────────────────────┐
│   Data Management    │                     │    Labeling Platform      │
│ Azure Blob Storage   │◄──────sync──────►   │  Label Studio (Azure App) │
└──────────────────────┘                     └───────────────────────────┘
            │                                        │
            ▼                                        ▼
┌───────────────────────────────────────────────────────────────────────┐
│                           Training Pipeline                            │
│  Azure ML compute ► MobileViT fine-tuning ► W&B tracking               │
└───────────────────────────────────────────────────────────────────────┘
            │                                        │
            ▼                                        ▼
┌──────────────────────┐                     ┌───────────────────────────┐
│     Model Registry   │                     │    Evaluation & Reports    │
│  Azure Blob + W&B    │                     │  Experiments, tables, IJCV │
└──────────────────────┘                     └───────────────────────────┘
            │                                        │
            ▼                                        ▼
┌─────────────────────────┐               ┌───────────────────────────────┐
│ Edge Deployment (APK)   │               │  Web Demo (Azure Static Web)  │
│ TorchScript/ONNX        │               │ FastAPI inference + Grad-CAMs │
└─────────────────────────┘               └───────────────────────────────┘
```

This high-level architecture guides infrastructure provisioning and documentation of data flow for IJCV reproducibility.
