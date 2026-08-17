# RUN PROJECT GUIDE

This is the definitive guide to running the KLA Image Restoration project. 
All commands below must be executed from the `<PROJECT_ROOT>` directory using the provided `.venv` virtual environment.

---

## A. Installation

Ensure you are using Windows, PowerShell, and Python 3.10+. Open PowerShell in the project root and run:

```powershell
cd <PROJECT_ROOT>
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\pip install -r requirements-gui.txt
```

---

## B. GPU Verification

To verify that your GPU is correctly configured and PyTorch can utilize CUDA, run the official smoke test:

```powershell
.venv\Scripts\python scripts\gpu_smoke_test.py
```
**Expected Output:**
- `CUDA available: True`
- GPU name (e.g., `NVIDIA GeForce RTX 2050`)
- PyTorch version and CUDA version
- Successful GPU tensor operation matrix multiplication.

Quick inline verification command:
```powershell
.venv\Scripts\python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('Available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## C. GUI Launch

To open the primary Graphical User Interface, run:

```powershell
.venv\Scripts\python app.py
```
This application launches an interactive dashboard allowing users to execute Single Image Restoration, Batch Restoration, Dataset Explorer, Benchmark tools, Training Monitors, Demo Mode, and the Final Test evaluation.

---

## D. Single-Image Restoration

The evaluation script natively processes directories. For batch integration with external wrappers, run:

```powershell
.venv\Scripts\python evaluation/evaluate.py --input_dir "<INPUT_FOLDER>" --output_dir "<OUTPUT_FOLDER>"
```
*Note: To process a single image, place the image in `<INPUT_FOLDER>` and the script will process it and output to `<OUTPUT_FOLDER>`.*

---

## E. Batch Restoration

Use the core evaluation script to perform batched dataset restorations. 
The script seamlessly handles grayscale images, tracks execution, preserves file names, and reports throughput:

```powershell
.venv\Scripts\python evaluation/evaluate.py --input_dir "<INPUT_FOLDER>" --output_dir "<OUTPUT_FOLDER>"
```

---

## F. Dataset Exploration

The training code expects the following structure relative to `<PROJECT_ROOT>`:
- `data/raw/train/`: Training degraded images and ground truth pairs.
- `data/raw/val_id/`: In-Distribution (ID) validation images.
- `data/raw/val_ood/`: Out-Of-Distribution (OOD) validation images.

---

## G. Benchmark

To execute a comprehensive latency and throughput benchmark using the active training configuration:

```powershell
.venv\Scripts\python evaluation/benchmark.py --config configs/train.yaml
```
**Metrics Extracted:** Warm-up completion, Mean Latency, Median Latency, P95, P99, Throughput (FPS), GPU Model, and Model Size.

---

## H. Training

To train the SemiNAFNet model natively:

```powershell
.venv\Scripts\python training/train.py --config configs/train.yaml
```
> **IMPORTANT:** This initiates a highly computationally intensive multi-hour training process (e.g., ~24 hours for 200 epochs). Checkpoints are saved to `results/final_training_gpu/` and logs to `results/final_training_gpu/experiment_log.csv`. Do **NOT** run this command casually.

### Resuming Training
To resume from a checkpoint (e.g., if interrupted), point to the specific `.pt` file using `--resume`:
```powershell
.venv\Scripts\python training/train.py --config configs/train.yaml --resume results/final_training_gpu/latest.pt
```

---

## I. Final Test Inference

This command processes the sequestered final competition test dataset. **Do NOT run this for training, tuning, or general evaluation.**

```powershell
.venv\Scripts\python evaluation/evaluate.py --input_dir "C:\Users\Admin\Downloads\Test_NoisyLR" --output_dir "C:\Users\Admin\Downloads\KLA_Final_Test_Outputs"
```

---

## J. Output Directory Documentation

| Operation | Input | Output |
| :--- | :--- | :--- |
| **Single/Batch Restoration** | `<INPUT_FOLDER>` | `<OUTPUT_FOLDER>` |
| **Training** | `configs/train.yaml` | `results/final_training_gpu/*.pt` |
| **Validation** | `configs/train.yaml` | `results/final_training_gpu/experiment_log.csv` |
| **Benchmark** | `configs/train.yaml` | `results/final_training_gpu/speed_benchmark.json` |
| **Final Test** | `<TEST_NOISYLR>` | `<FINAL_OUTPUT>` |

---

## COMMAND CHEAT SHEET

- **GPU Check**:
  `.venv\Scripts\python scripts\gpu_smoke_test.py`
- **Health Check**:
  `.venv\Scripts\python scripts\project_health_check.py`
- **GUI**:
  `.venv\Scripts\python app.py`
- **Tests**:
  `.venv\Scripts\python -m pytest tests/`
- **Training**:
  `.venv\Scripts\python training/train.py --config configs/train.yaml`
- **Evaluation**:
  `.venv\Scripts\python evaluation/evaluate.py --input_dir "<INPUT>" --output_dir "<OUTPUT>"`
- **Benchmark**:
  `.venv\Scripts\python evaluation/benchmark.py --config configs/train.yaml`
- **Final Test (DO NOT RUN UNTIL FINAL MODEL FROZEN)**:
  `.venv\Scripts\python evaluation/evaluate.py --input_dir "<TEST_NOISYLR>" --output_dir "<FINAL_OUTPUT>"`
