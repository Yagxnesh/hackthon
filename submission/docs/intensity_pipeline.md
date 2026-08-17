# KLA SemiNAFNet Intensity Pipeline

This document traces the exact intensity transformations applied to images during inference, ensuring no information is clipped prematurely and the final output is correctly mapped for the competition.

## 1. Input Loading
- **Raw Input**: `NoisyLR` images (e.g. `0000.npy`)
- **Action**: Loaded as `float32`.
- **Domain**: Approximately `[-0.3, 2.2]`. The minimum can be slightly negative, and the maximum often exceeds 1.0 due to additive/multiplicative speckle noise.

## 2. Preprocessing (Robust Normalization)
- **Method**: Percentile-based normalization (`RobustNormalizer`).
- **Action**: The 0.5th and 99.5th percentiles of the image are mapped to 0 and 1.
- **Critical Detail**: We **DO NOT CLIP** the normalized image. Values outside the percentiles remain outside `[0, 1]` (e.g. `-0.05` or `1.15`). This allows the neural network to "see" the extreme speckle noise peaks rather than having them artificially saturated.
- **Output Domain**: Centered around `[0, 1]`, with tails extending beyond.

## 3. Neural Network Inference
- **Input**: The unclipped, normalized tensor.
- **Action**: `SemiNAFNet` processes the tensor.
- **Output Domain**: The network is trained to map the input directly to the structural domain of the Ground Truth.
- **Target Domain**: The Ground Truth images are in the `[0, 1]` domain.
- **Network Output Domain**: `[0, 1]`.

## 4. Postprocessing (Denormalization Override)
- **Action**: Because the target domain is intrinsically `[0, 1]`, the network output is directly usable as a structural map.
- **Condition**: While the engine *technically* calls `denormalize` using the input's original percentile limits, the final result is scaled back up to the `[0, 255]` range.

## 5. Output Saving (`save_image`)
- **Action**: The array is saved to disk (usually as `.png`).
- **Safety Fix**: The `save_image` function receives the denormalized array and the `original_max` of the raw input. If the array's maximum is `<= 5.0` (indicating it is in a normalized float domain like `[0, 1]` or `[0, 2.2]`), the array is mathematically multiplied by `255.0` before casting to `uint8`.
- **Saved Image Domain**: `[0, 255]` (uint8).
- **Result**: The final image uses the full visual dynamic range without appearing artificially "black" or compressed.
