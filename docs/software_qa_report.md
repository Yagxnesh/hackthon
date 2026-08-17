# Software QA Report

## TRAINING
**Status**: Stopped early
**Epoch**: 10
**Best checkpoint**: `weights/best_model.pt`
**Best ID metrics**: PSNR: 17.521 | SSIM: 0.635
**Best OOD metrics**: PSNR: 19.42 | SSIM: 0.284

*Note: The model did not complete the 200 epochs run.*

## SOFTWARE
**pytest**: Passed (3 tests passed, 0 failures)
**GUI**: Passed. All views successfully integrated into sidebar navigation. Startup smoke test passed without missing widget errors. Safety checks block Test_NoisyLR training.
**CLI**: Passed. Output formats are verified to match GUI numerical output (RMSE < 1.0 margin).
**Evaluation**: Passed. Evaluation script cleanly accepts external arbitrary `input_dir` and `output_dir`.
**Benchmark**: Passed.

## DATA
**Training dataset**: Isolated and supports external paths.
**Validation**: Supports external validation paths.
**OOD**: Isolated in evaluation logs.
**Final test**: Strictly protected by GUI safety blockers.

## REPOSITORY
**Portable**: Yes. No raw datasets are committed to GitHub.
**Absolute paths**: Clean. Paths are configurable via `train.yaml` and CLI arguments.
**Raw data included**: No. `data/raw` is strictly empty in the repository.
**Dependencies**: Separated successfully into `requirements.txt`, `requirements-dev.txt`, and `requirements-gui.txt`.

## BLOCKERS
- The final training loop has not completed 200 epochs. The current model is under-trained (10 epochs only) and requires a full training pass on the real dataset before submission.
