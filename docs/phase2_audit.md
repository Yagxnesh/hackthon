# Phase 2 Pre-Optimization Audit

This document is a requirement before beginning the Phase 2 real-dataset optimization for the KLA AI-Based Restoration Hackathon. It outlines the current state of the repository, what works, what has been tested, and potential vulnerabilities before interacting with the real dataset.

## What Currently Works
- **Architecture**: The `SemiNAFNet` model successfully initializes and runs forward/backward passes.
- **Training Pipeline**: `training/train.py` executes successfully. It handles AMP (Automatic Mixed Precision) and gradient scaling.
- **Evaluation Pipeline**: `evaluation/evaluate.py` successfully runs end-to-end, automatically detecting input dimensions and saving the scaled output.
- **Evaluation Tools**: `scripts/visualization.py`, `scripts/baselines.py`, `scripts/ablation.py`, and `scripts/robustness_test.py` execute without errors.
- **Data Loaders**: `data/dataset.py` successfully loads paired images and handles basic augmentation.

## What Has Actually Been Tested
- **Synthetic Inference Latency**: The model achieves ~40-50ms inference time per image on the RTX 5060 Ti for 128x128 -> 256x256 images.
- **Synthetic Training Convergence**: A 10-epoch dry run on 7 synthetic images successfully converged (Loss 0.1929 -> 0.1909, PSNR 17.52).
- **Synthetic OOD Robustness**: The `robustness_test.py` script verified that the model does not completely crash when subjected to severe synthetic speckle, Gaussian noise, blur, or low contrast.
- **Environment**: PyTorch 2.11.0 + CUDA 12.8 runs correctly on the host machine.

## What Was Only Tested Synthetically (And Must Be Retested on Real Data)
- **ALL METRICS**: The reported 17.52 PSNR and inference latencies are exclusively on synthetic geometric shapes. **They do not represent the competition performance.**
- **Noise Characteristics**: The synthetic speckle noise variance was set arbitrarily. The real KLA dataset's speckle properties remain unknown.
- **Model Capacity**: The 0.78M parameter size may be too small or too large for the actual complexity of semiconductor structures.
- **Loss Weights**: The current weights ($\lambda_{charbonnier}=1.0$, $\lambda_{ssim}=0.1$, $\lambda_{grad}=0.05$, $\lambda_{freq}=0.05$, $\lambda_{consistency}=0.01$) were chosen via heuristics, not empirical tuning on real data.

## What is Unverified
- **Real Dataset Alignment**: We have not verified if the real KLA degraded/GT pairs are perfectly spatially aligned.
- **Input Intensity Range**: We do not know the actual bounds of the real degraded images (whether they exceed [0, 255]).
- **Image Formats**: The current script assumes 8-bit PNGs or simple TIFFs. We have not verified the bit-depth of the real data.
- **True OOD Generalization**: The model has not been tested against the specific types of structures or noise variations present in the real KLA test set.

## Potential Bugs & Vulnerabilities
- **Evaluation Script Unicode Issue**: Fixed during synthetic testing, but other OS-specific path handling bugs may emerge with real data.
- **Data Leakage**: The current `train.py` assumes a simple directory split. If the real data contains highly similar structural patches across different images, a naive random split will cause severe data leakage and artificially inflate validation metrics.
- **Normalization Clipping**: If the real data contains extreme values due to multiplicative noise, the current dynamic percentile normalizer might need its `p_min`/`p_max` parameters tuned to avoid washing out subtle details.

## Recommended Phase 2 Changes
1. **Acquire the Real Dataset**: This is the absolute priority. No further architectural changes should be made until the real data is profiled.
2. **Implement Structural Clustering for Splits**: Ensure the Train/Val split is based on structural similarity to prevent leakage.
3. **Calibrate Degradation**: Measure the exact variance of the real speckle noise and adjust the `RestorationAugmenter` accordingly.
4. **Conduct Empirical Ablations**: Systematically test every loss component and architecture branch on the real dataset to justify its inclusion.
