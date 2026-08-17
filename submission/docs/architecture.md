# Architecture Documentation

## SemiNAFNet — Semiconductor-optimized NAFNet

### Design Philosophy

SemiNAFNet is a lightweight joint denoising + super-resolution architecture
specifically designed for grayscale semiconductor inspection imagery.

Key principles:
1. **Activation-free**: Following NAFNet (ECCV 2022), we avoid nonlinear activation
   functions. Instead, SimpleGate (channel-split multiplication) provides implicit
   nonlinearity through gating.

2. **Joint restoration**: The network simultaneously denoises and upscales,
   avoiding the error accumulation of sequential pipelines.

3. **Noise-aware**: A dedicated branch estimates noise-level features to help
   the main restoration path adapt to varying degradation strengths.

4. **Anti-hallucination**: No GAN losses are used. The model reconstructs
   from evidence, not from learned priors about "what looks good."

### Architecture Diagram

```
Input (1ch, H×W)
  │
  ├──[Bicubic Upsample ×2]──────────────────────────┐ (residual skip)
  │                                                   │
  ▼                                                   │
[Shallow Feature Extraction]  3×3 Conv → C ch         │
  │                                                   │
  ▼                                                   │
[Encoder Level 1]  2× NAFBlock, C ch, H×W             │
  │ ├──skip──────────────────────────────────────┐    │
  ▼                                               │    │
[Downsample]  StrideConv → 2C ch, H/2             │    │
  │                                               │    │
  ▼                                               │    │
[Encoder Level 2]  2× NAFBlock, 2C ch, H/2×W/2   │    │
  │ ├──skip────────────────────────────────┐     │    │
  ▼                                         │     │    │
[Downsample]  StrideConv → 4C ch, H/4       │     │    │
  │                                         │     │    │
  ▼                                         │     │    │
[Bottleneck]  4× NAFBlock, 4C ch, H/4×W/4  │     │    │
  │                                         │     │    │
  ▼                                         │     │    │
[Upsample + Skip Fusion]  → 2C ch, H/2     ◄┘     │    │
  │                                               │    │
  ▼                                               │    │
[Decoder Level 2]  2× NAFBlock, 2C ch            │    │
  │                                               │    │
  ▼                                               │    │
[Upsample + Skip Fusion]  → C ch, H×W           ◄┘    │
  │                                                    │
  ▼                                                    │
[Decoder Level 1]  2× NAFBlock, C ch                  │
  │                                                    │
  ▼                                                    │
[Noise-Aware Branch]  Estimates + fuses noise features │
  │                                                    │
  ▼                                                    │
[PixelShuffle ×2]  → C ch, 2H×2W                     │
  │                                                    │
  ▼                                                    │
[HR Refinement]  2× NAFBlock, C ch, 2H×2W            │
  │                                                    │
  ▼                                                    │
[Output Conv]  3×3 Conv → 1ch                         │
  │                                                    │
  + ◄──────────────────────────────────────────────────┘
  │  (Residual addition)
  ▼
Output (1ch, 2H×2W)
```

### NAFBlock Structure

```
Input
  │
  ├──────────────────────────── skip ──────────┐
  ▼                                             │
[LayerNorm2d]                                   │
[1×1 Conv → 2C ch]  (expand)                   │
[3×3 DWConv]  (spatial mixing, groups=2C)       │
[SimpleGate]  → C ch  (channel-split multiply)  │
[SCA]  (simplified channel attention)            │
[1×1 Conv → C ch]  (project back)               │
  │                                             │
  × β₁ ◄──────────── + ◄────────────────────────┘
  │
  ├──────────────────────────── skip ──────────┐
  ▼                                             │
[LayerNorm2d]                                   │
[1×1 Conv → 2C ch]  (expand)                   │
[SimpleGate]  → C ch  (channel mixing)          │
[1×1 Conv → C ch]  (project back)               │
  │                                             │
  × β₂ ◄──────────── + ◄────────────────────────┘
  │
  ▼
Output
```

### Model Specifications (Default Config)

| Property | Value |
|----------|-------|
| Base channels (C) | 32 |
| Encoder blocks | [2, 2, 4] |
| Decoder blocks | [2, 2] |
| Refinement blocks | 2 |
| SR scale | ×2 |
| Noise-aware branch | Yes |
| Total parameters | ~0.78M |
| Checkpoint size | ~3.1 MB |
| GPU inference (128→256) | ~40ms |
| GPU inference (256→512) | ~42ms |
| Estimated GFLOPs (256×256) | ~24 |
