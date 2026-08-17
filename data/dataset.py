"""
Dataset classes for KLA image restoration.
Handles paired loading of degraded inputs and ground-truth targets
with automatic scale detection and proper intensity handling.
"""

import os
import glob
import random
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from .preprocessing import RobustNormalizer
from .augmentation import RestorationAugmenter


class RestorationDataset(Dataset):
    """
    Paired dataset for image restoration (degraded → ground truth).

    Supports:
    - Automatic pair matching via filename conventions
    - Automatic scale detection from image dimensions
    - Configurable intensity normalization
    - Optional augmentation
    - Both full-image and random-crop training

    Expected directory structure (flexible):
        data_dir/
        ├── input/  (or degraded/, LR/, low_resolution/)
        │   ├── img001.png
        │   └── ...
        └── target/ (or GT/, HR/, high_resolution/, ground_truth/)
            ├── img001.png
            └── ...
    """

    INPUT_FOLDER_NAMES = ['input', 'degraded', 'LR', 'low_resolution', 'noisy',
                          'Input', 'Degraded', 'Low', 'Noisy']
    TARGET_FOLDER_NAMES = ['target', 'GT', 'HR', 'high_resolution', 'ground_truth',
                           'clean', 'Target', 'Clean', 'GroundTruth', 'Ground_Truth']
    SUPPORTED_EXTS = {'.png', '.tif', '.tiff', '.bmp', '.jpg', '.jpeg', '.npy'}

    def __init__(
        self,
        data_dir: str,
        input_subdir: Optional[str] = None,
        target_subdir: Optional[str] = None,
        patch_size: Optional[int] = None,
        augment: bool = False,
        normalizer: Optional[RobustNormalizer] = None,
        augmenter: Optional[RestorationAugmenter] = None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.augment = augment
        self.normalizer = normalizer or RobustNormalizer()
        self.augmenter = augmenter

        # Auto-detect input/target directories
        self.input_dir, self.target_dir = self._find_dirs(input_subdir, target_subdir)

        # Find and pair images
        self.pairs = self._find_pairs()

        if len(self.pairs) == 0:
            raise ValueError(
                f"No paired images found in {data_dir}. "
                f"Searched input dirs: {self.INPUT_FOLDER_NAMES}, "
                f"target dirs: {self.TARGET_FOLDER_NAMES}"
            )

    def _find_dirs(self, input_subdir, target_subdir) -> Tuple[Path, Path]:
        """Auto-detect input and target directories."""
        if input_subdir and target_subdir:
            return self.data_dir / input_subdir, self.data_dir / target_subdir

        input_dir = None
        target_dir = None

        for name in self.INPUT_FOLDER_NAMES:
            candidate = self.data_dir / name
            if candidate.is_dir():
                input_dir = candidate
                break

        for name in self.TARGET_FOLDER_NAMES:
            candidate = self.data_dir / name
            if candidate.is_dir():
                target_dir = candidate
                break

        if input_dir is None or target_dir is None:
            # Fall back: check if data_dir itself has subfolders with images
            subdirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
            if len(subdirs) == 2:
                # Assume alphabetical: first = input, second = target
                subdirs.sort()
                input_dir, target_dir = subdirs[0], subdirs[1]
            else:
                raise ValueError(
                    f"Cannot auto-detect input/target directories in {self.data_dir}. "
                    f"Please specify input_subdir and target_subdir."
                )

        return input_dir, target_dir

    def _find_pairs(self) -> List[Tuple[Path, Path]]:
        """Find matching input-target image pairs by filename."""
        input_files = {}
        for f in self.input_dir.iterdir():
            if f.suffix.lower() in self.SUPPORTED_EXTS:
                input_files[f.stem] = f

        pairs = []
        for f in sorted(self.target_dir.iterdir()):
            if f.suffix.lower() in self.SUPPORTED_EXTS:
                if f.stem in input_files:
                    pairs.append((input_files[f.stem], f))

        return pairs

    def _load_image(self, path: Path) -> np.ndarray:
        """Load image as float32 numpy array, preserving original range."""
        if path.suffix.lower() == '.npy':
            img = np.load(str(path)).astype(np.float32)
        elif path.suffix.lower() in ('.tif', '.tiff'):
            img = np.array(Image.open(str(path))).astype(np.float32)
        else:
            img = np.array(Image.open(str(path))).astype(np.float32)

        # Ensure 2D (grayscale)
        if img.ndim == 3:
            img = img.mean(axis=2)  # Convert RGB to grayscale if needed

        return img

    def _random_crop(self, lr: np.ndarray, hr: np.ndarray,
                     patch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Extract aligned random crops from LR and HR images."""
        lr_h, lr_w = lr.shape
        hr_h, hr_w = hr.shape

        # Determine scale factor
        scale = hr_h // lr_h

        lr_patch = patch_size // scale
        if lr_h < lr_patch or lr_w < lr_patch:
            return lr, hr

        # Random crop coordinates for LR
        top = random.randint(0, lr_h - lr_patch)
        left = random.randint(0, lr_w - lr_patch)

        lr_crop = lr[top:top + lr_patch, left:left + lr_patch]
        hr_crop = hr[top * scale:(top + lr_patch) * scale,
                     left * scale:(left + lr_patch) * scale]

        return lr_crop, hr_crop

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        input_path, target_path = self.pairs[idx]

        # Load images (preserve original intensity range — DO NOT clip)
        lr = self._load_image(input_path)
        hr = self._load_image(target_path)

        # Random crop if specified
        if self.patch_size is not None:
            lr, hr = self._random_crop(lr, hr, self.patch_size)

        # Augmentation (applied to both LR and HR consistently)
        if self.augment and self.augmenter is not None:
            lr, hr = self.augmenter(lr, hr)

        # Normalize input with RobustNormalizer
        lr_norm = self.normalizer.normalize(lr)
        
        # Target must maintain absolute scale, DO NOT use percentile normalizer on it.
        # Check if GT is [0, 255] or [0, 1]
        if hr.max() > 2.0:
            hr_norm = hr / 255.0
        else:
            hr_norm = hr

        # Convert to tensors: (H, W) → (1, H, W)
        lr_tensor = torch.from_numpy(lr_norm).unsqueeze(0).float()
        hr_tensor = torch.from_numpy(hr_norm).unsqueeze(0).float()

        return {
            'input': lr_tensor,
            'target': hr_tensor,
            'input_path': str(input_path),
            'target_path': str(target_path),
            'filename': input_path.stem,
        }


class InferenceDataset(Dataset):
    """
    Dataset for inference (no ground truth needed).
    Loads all images from a directory.
    """

    SUPPORTED_EXTS = {'.png', '.tif', '.tiff', '.bmp', '.jpg', '.jpeg', '.npy'}

    def __init__(self, input_dir: str, normalizer: Optional[RobustNormalizer] = None):
        self.input_dir = Path(input_dir)
        self.normalizer = normalizer or RobustNormalizer()

        self.files = sorted([
            f for f in self.input_dir.iterdir()
            if f.suffix.lower() in self.SUPPORTED_EXTS
        ])

        if len(self.files) == 0:
            raise ValueError(f"No supported images found in {input_dir}")

    def _load_image(self, path: Path) -> Tuple[np.ndarray, dict]:
        """Load image and return with metadata for post-processing."""
        if path.suffix.lower() == '.npy':
            img = np.load(str(path)).astype(np.float32)
        else:
            img = np.array(Image.open(str(path))).astype(np.float32)

        if img.ndim == 3:
            img = img.mean(axis=2)

        metadata = {
            'original_min': float(img.min()),
            'original_max': float(img.max()),
            'original_dtype': str(img.dtype),
            'height': img.shape[0],
            'width': img.shape[1],
        }

        return img, metadata

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        path = self.files[idx]
        img, metadata = self._load_image(path)

        img_norm = self.normalizer.normalize(img)
        tensor = torch.from_numpy(img_norm).unsqueeze(0).float()

        return {
            'input': tensor,
            'path': str(path),
            'filename': path.stem,
            'extension': path.suffix,
            'metadata': metadata,
        }
