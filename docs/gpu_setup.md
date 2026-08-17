# KLA Image Restoration - GPU & CUDA Setup

This document outlines the correct procedure to configure the environment with full NVIDIA GPU and CUDA support, ensuring that training and inference do not quietly fall back to CPU processing.

## 1. Verify NVIDIA Driver & GPU Compatibility
Before installing any PyTorch packages, ensure the system recognizes the GPU.

Open a terminal or PowerShell and run:
```bash
nvidia-smi
```

**Expected output**:
You should see a table displaying your GPU model (e.g., `NVIDIA GeForce RTX 2050`), driver version, and `CUDA Version` (the maximum CUDA Toolkit version supported by your driver).

*If this command fails, you must install or update your NVIDIA Drivers from the [official NVIDIA website](https://www.nvidia.com/Download/index.aspx).*

## 2. Virtual Environment Setup
Ensure you are operating within a clean Python 3 virtual environment.

```bash
# Create the environment (Windows)
python -m venv .venv

# Activate the environment
.venv\Scripts\activate
```

## 3. Install CUDA-Enabled PyTorch
By default, some package managers may install a CPU-only build of PyTorch. To guarantee GPU acceleration, you must explicitly point `pip` to the official PyTorch CUDA package index.

Check your driver's max supported CUDA version (from `nvidia-smi`). If it supports 12.1 or newer, install PyTorch with the `cu124` index:

```bash
# First, remove any conflicting installations
pip uninstall -y torch torchvision torchaudio

# Install the official CUDA-enabled PyTorch (example uses cu124 for CUDA 12.4)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

*Note: You do **not** need to install the full NVIDIA CUDA Toolkit on your system just for PyTorch. PyTorch bundles its own necessary CUDA runtime libraries.*

## 4. Verify the Installation
To confirm that PyTorch successfully detects your GPU, run the following Python snippet:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

**Expected Output:**
```
CUDA available: True
GPU: NVIDIA GeForce RTX 2050
```

## 5. Run GPU Smoke Tests
Before running long training jobs, execute the provided smoke tests to verify tensor allocation, matrix multiplication, and model forward passes function correctly on the GPU.

```bash
# 1. Basic Tensor & MatMul Test
python scripts/gpu_smoke_test.py

# 2. Model Latency & Memory Test
python scripts/model_smoke_test.py

# 3. 2-Batch Training Loop Test (verifies optimizer, loss, and AMP)
python scripts/tiny_train_smoke_test.py
```

If all tests report `ALL TESTS PASSED`, your environment is fully repaired and ready for the 200-epoch convergence training run.
