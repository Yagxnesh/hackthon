# Data Utilization Analysis

## The Discrepancy
During Phase 4, there was an apparent discrepancy: the project had downloaded a raw labeled training directory containing "6,400" samples, but the structural clustering script (`create_splits.py`) only output a combined 3,200 pairs across the train/val_id/val_ood splits (2736 + 328 + 136). The initial assumption was that 50% of the data had been arbitrarily discarded or left unused.

## The Resolution
An exhaustive file trace reveals that the "6,400" figure cited previously was a misinterpretation of the raw file count. 

The directory `C:\Users\Admin\Downloads\train` contains exactly **6,400 individual valid image files**, ignoring hidden macOS system files (`__MACOSX`). Because the dataset is provided as pairs (one degraded input image and one clean ground truth image for every sample), these 6,400 individual files represent precisely **3,200 image pairs**.

## Utilization Strategy
Because the total theoretical maximum number of labeled pairs is 3,200, our structural split currently utilizes **100% of the available data**.

The current allocation is:
- **Train**: 2,736 pairs (~85.5%)
- **Validation ID**: 328 pairs (~10.25%)
- **Validation OOD**: 136 pairs (~4.25%)

This split is structurally sound, allocating a single KMeans cluster entirely to the OOD validation set, and splitting the remaining clusters in a 90/10 ratio to form the Train and ID Validation sets. 

## Conclusion
There is no unused data. We do not need to redesign the validation strategy to incorporate discarded samples because none were discarded. We can proceed to final training using the existing `data/raw/train`, `val_id`, and `val_ood` directories.
