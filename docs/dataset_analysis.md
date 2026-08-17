# Dataset Analysis Report

## Overview

This document captures the findings from reverse-engineering the degradation pipeline
applied to the KLA semiconductor inspection dataset.

## Degradation Model

The degradation process for semiconductor inspection images can be modeled as:

```
y = D(blur(x, k), s) * n_speckle + n_gaussian
```

Where:
- `x` is the clean high-resolution ground truth
- `k` is a blur kernel (likely Gaussian, small sigma)
- `D(·, s)` is spatial downsampling by factor `s` (×2)
- `n_speckle` is multiplicative speckle noise (distribution TBD from real data)
- `n_gaussian` is additive Gaussian noise

## Key Findings

> **NOTE**: The findings below are based on SYNTHETIC test data generated for pipeline
> validation. They will be updated once the real KLA dataset is analyzed.

### Scale Factors
- 128×128 input → 256×256 ground truth (×2)
- 256×256 input → 512×512 ground truth (×2)

### Intensity Range
- **Degraded inputs may exceed GT range** due to multiplicative speckle noise
- This confirms: DO NOT naively clip inputs to [0, 255] before the network

### Noise Characteristics
- **Multiplicative component**: Signal-dependent, consistent with speckle physics
- **Additive component**: Approximately Gaussian
- Noise variance increases with signal intensity (signal-dependent)

### Implications for Model Design
1. Robust input normalization (percentile-based, not min-max)
2. Joint denoising + super-resolution (not sequential)
3. Noise-aware feature branch for varying noise levels
4. Data consistency loss enforcing D(restored) ≈ observed

## Analysis Scripts

Run the dataset audit:
```bash
python scripts/dataset_audit.py --data_dir data/raw/train --output_dir results/
```

This generates:
- `results/dataset_report.json` — comprehensive statistics
- `results/dataset_statistics.csv` — per-image metrics
- `results/histograms/` — intensity distribution plots
