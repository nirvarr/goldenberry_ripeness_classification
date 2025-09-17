# IJCV Manuscript Outline

## Title
Goldenberry Ripeness Classification on Mobile Devices via MobileViT with Licensing-Compliant Web Data

## Authors
- Nirvar Roy Vaskar (primary)
- Collaborators TBD

## Abstract (draft bullet points)
- Motivation: reduce post-harvest loss and enable field-side ripeness assessment.
- Contribution: dataset assembled from licensed web images with explicit permissions.
- Approach: MobileViT fine-tuning, quantization-aware training, calibration.
- Results: accuracy/F1, edge latency, robustness tests.
- Impact: open-source release & reproducibility assets.

## 1. Introduction
- Global importance of goldenberries and challenge of manual ripeness assessment.
- Edge constraints and need for lightweight transformers.
- Summary of contributions (dataset, model, deployment, reproducibility artifacts).

## 2. Related Work
- Agricultural ripeness classification.
- Mobile-friendly vision transformers.
- Ethical data sourcing in computer vision.

## 3. Dataset Construction
- Source discovery & permission protocol.
- Annotation pipeline and quality assurance.
- Dataset statistics (class balance, lighting conditions, geographic spread).
- Data card reference and availability statement.

## 4. Methodology
- Preprocessing and augmentation strategies.
- MobileViT architecture, training setup, and hyperparameter search.
- Quantization-aware training and deployment optimization.
- Loss functions, calibration, and uncertainty estimation.

## 5. Experiments
- Experimental setup (splits, hardware, metrics).
- Baseline comparisons (CNN, MobileNetV3).
- Ablations (augmentation policies, distillation, class weighting).
- Robustness tests (lighting shifts, occlusions, compression).
- Statistical significance (confidence intervals, McNemar).

## 6. Deployment & Applications
- Android benchmark methodology.
- FastAPI service design and monitoring.
- Field deployment considerations.

## 7. Ethical Considerations
- Licensing compliance, attribution, data privacy.
- Potential misuse and mitigation.
- Sustainability and socio-economic impact.

## 8. Reproducibility Statement
- Code/data availability, environment details, randomness handling.
- External dependencies, cloud setup scripts.

## 9. Conclusion & Future Work
- Summary of findings.
- Extensions (multi-class ripeness stages, disease detection, spectral sensors).

## Appendices
- Extended tables and figures.
- Permission logs and data schema snapshots.
- Hyperparameter grids and sweep results.
