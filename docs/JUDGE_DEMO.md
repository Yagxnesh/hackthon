# KLA Image Restoration - Judge Demonstration Workflow

This workflow dictates the official, strictly offline demonstration sequence intended to be showcased to the judges.

> **CRITICAL**: Do **NOT** connect to the internet during the demo. Do **NOT** access the `Test_NoisyLR` final test data. All operations must run strictly on local validation datasets using local checkpoints.

### STEP 1: Initialization
Launch the primary Graphical User Interface:
```powershell
.venv\Scripts\python app.py
```

### STEP 2: Demo Mode
Navigate to the **Demo Mode** tab from the main dashboard.

### STEP 3: Validation Example
Select an In-Distribution (ID) or Out-Of-Distribution (OOD) degraded validation image from the local dataset folder.

### STEP 4: Execution
Click the **Run Restoration** button to execute the `SemiNAFNet` inference loop.

### STEP 5: Visual Examination
Review the generated multi-panel display showcasing:
- **Input Image** (Degraded)
- **Bicubic Interpolation** (Baseline)
- **SemiNAFNet** (Restored)
- **Ground Truth** (Reference)

### STEP 6: Metrics Validation
Point the judges' attention to the precise metric blocks:
- **PSNR**
- **SSIM**
- **Inference Latency**

### STEP 7: Benchmark Suite
Navigate to the **Benchmark** tab to validate system performance.

### STEP 8: Quantitative Throughput
Run the benchmark. Explicitly showcase:
- Target **GPU Architecture** (e.g. RTX 2050)
- **Model Size** & Parameters
- Target **Latency** (Mean/Median/P95)
- Sustained **Throughput** (FPS)

### STEP 9: Dataset Explorer
Navigate to the **Dataset Explorer** tab. Show the dataset properties, emphasizing the strict intensity range tracking, resolution bounds, and the sample statistics validating robust generalization.

### STEP 10: Final Briefing
Brief the panel on the foundational pillars of the architecture:
- Aggressive noise restoration coupled with highly parallelized Super-Resolution.
- Extensive OOD (Out-of-Distribution) generalization.
- Implementation of the **Anti-Hallucination Loss** functions.
- Computationally lightweight, low-parameter execution ensuring deployment readiness.
