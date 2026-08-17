# KLA AI-Based Restoration of Degraded Images for Semiconductor Inspection

## Problem

Semiconductor inspection images suffer from multiple degradations:
- **Speckle noise** (multiplicative)
- **Gaussian noise / blur**
- **Spatial resolution reduction** (×2 downsampling)

The task is to restore degraded low-resolution images to clean full-resolution ground truth:
- `128×128 → 256×256`
- `256×256 → 512×512`

**Key challenge**: The test set contains out-of-distribution samples, so the model must generalize beyond training patterns.

## Proposed Solution: SemiNAFNet

A lightweight, NAFNet-inspired joint denoising + super-resolution architecture specifically designed for grayscale semiconductor inspection imagery.

### Architecture

```
Degraded Image (1ch, H×W)
    ↓
Robust Percentile Normalization
    ↓
Shallow Feature Extraction (3×3 Conv)
    ↓
Multi-Scale Encoder (3 levels, NAFBlocks)
    Level 1: H×W,    32ch,  2 NAFBlocks
    Level 2: H/2,    64ch,  2 NAFBlocks
    Level 3: H/4,    128ch, 4 NAFBlocks (bottleneck)
    ↓
Skip-Connected Decoder (symmetric)
    ↓
Noise-Aware Feature Branch + Fusion
    ↓
PixelShuffle ×2 Upsampling
    ↓
High-Resolution Refinement (2 NAFBlocks)
    ↓
Residual Reconstruction (+ bicubic upsampled input)
    ↓
Restored Image (1ch, 2H×2W)
```

### Why This Architecture?

1. **NAFBlocks** (activation-free): Proven SOTA efficiency for image restoration (ECCV 2022)
2. **Joint restoration**: Denoising and super-resolution learned simultaneously, not sequentially
3. **Noise-aware branch**: Adapts to varying noise levels for OOD robustness
4. **Residual learning**: Stable training, the network only learns the correction
5. **No GAN losses**: Prevents hallucination — critical for semiconductor inspection accuracy
6. **Lightweight**: ~2.5M parameters, fast inference

### Loss Function

```
L_total = L_Charbonnier + 0.1·L_SSIM + 0.05·L_gradient + 0.05·L_frequency + 0.01·L_consistency
```

- **Charbonnier**: Robust pixel-level reconstruction
- **SSIM**: Structural fidelity
- **Gradient (Sobel)**: Edge/structure preservation
- **Frequency (FFT)**: High-frequency detail preservation
- **Data consistency**: Physical plausibility (D(restored) ≈ observed)

## Installation

```bash
git clone <repo-url>
cd kla-image-restoration
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux:
# source .venv/bin/activate

# Core requirements
pip install -r requirements.txt

# GUI requirements (optional)
pip install -r requirements-gui.txt

# Development and testing requirements (optional)
pip install -r requirements-dev.txt
```

### PyTorch with CUDA (recommended)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Dataset

**NOTE: The `data/raw/` directory in this repository is intentionally empty.**
Do NOT commit large datasets (`.npy` files, ZIP files) to version control. The model accepts external paths to local datasets.

You should place or keep your datasets anywhere on your local machine and pass the paths via configuration or the GUI. 

For example, your local training and test data can be structured anywhere:
```
C:\path\to\train\
├── GT\        (ground truth images)
└── NoisyLR\   (degraded images)

C:\path\to\Test_NoisyLR\
└── (degraded test images)
```

### Dataset Audit
```bash
python scripts/dataset_audit.py --data_dir data/raw/train
```

## Training

```bash
python training/train.py --config configs/train.yaml
```

### Quick sanity check
```bash
python training/train.py --config configs/train.yaml --epochs 5 --dry_run
```

## Tests

To run the test suite, ensure development dependencies are installed:
```bash
python -m pytest
```

## Evaluation & Final Test Inference

The pipeline supports generating outputs for the final unseen competition test data.
**Test data is treated strictly as inference-only.** Ground truth is not expected, and outputs are generated directly at the target resolution. Quality metrics (PSNR, SSIM, LPIPS) will NOT be computed against the test set to avoid implicit tuning.

### CLI Inference
Run the final CLI benchmark (works recursively):

```bash
python evaluation/evaluate.py --input_dir "PATH_TO_TEST_DATA" --output_dir "PATH_TO_OUTPUT"
```

Optional arguments:
```bash
python evaluation/evaluate.py \
    --input_dir test_images/ \
    --output_dir restored/ \
    --weights weights/best_model.pt \
    --device cuda
```

### GUI Inference
Alternatively, launch the Interactive GUI and navigate to **Final Test Inference**:
```bash
python app.py
```

## Benchmark

```bash
python evaluation/benchmark.py
```

## Metrics

| Metric | Description |
|--------|-------------|
| PSNR | Peak Signal-to-Noise Ratio (higher = better) |
| SSIM | Structural Similarity Index (higher = better) |
| LPIPS | Learned Perceptual Image Patch Similarity (lower = better) |
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |

## Model Weights

Place trained model at: `weights/best_model.pt`

The evaluation script auto-detects weights from the `weights/` directory.

## Repository Structure

```
kla-image-restoration/
├── configs/          # YAML configuration files
├── data/             # Dataset handling, preprocessing, augmentation
├── models/           # SemiNAFNet architecture, NAFBlocks, losses
├── training/         # Training loop, validation, checkpointing
├── evaluation/       # Metrics, evaluation script, benchmarking
├── inference/        # Inference with optional TTA
├── scripts/          # Dataset audit, baselines, ablation
├── weights/          # Model checkpoints
├── results/          # Metrics, visualizations, reports
├── docs/             # Documentation
└── submission/       # Presentation materials
```

## Hardware

- **Development**: NVIDIA RTX 5060 Ti (16GB VRAM)
- **Final evaluation**: H100 GPU

## Limitations

- Model performance depends on real dataset characteristics (currently built for pipeline validation with synthetic data)
- LPIPS metric requires the `lpips` package
- TTA mode increases latency by ~4×

## References

1. Chen et al., "Simple Baselines for Image Restoration" (NAFNet), ECCV 2022
2. Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data", ICCVW 2021
3. Goodman, "Speckle Phenomena in Optics", 2007

## License

MIT License
