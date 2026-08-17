"""Generate synthetic test data for pipeline validation."""
import sys
sys.path.insert(0, '.')

import numpy as np
from PIL import Image
from pathlib import Path
from scipy.ndimage import gaussian_filter, zoom


def generate_synthetic_semiconductor_image(size=256, seed=None):
    """Generate a synthetic image mimicking semiconductor patterns."""
    if seed is not None:
        np.random.seed(seed)

    img = np.zeros((size, size), dtype=np.float32)

    # Grid pattern (mimics semiconductor circuit layout)
    for i in range(0, size, size // 8):
        img[max(0, i-1):i+2, :] = 200
        img[:, max(0, i-1):i+2] = 200

    # Random rectangular features
    for _ in range(20):
        x = np.random.randint(0, size - 20)
        y = np.random.randint(0, size - 20)
        w = np.random.randint(5, 30)
        h = np.random.randint(5, 30)
        intensity = np.random.randint(100, 255)
        img[y:min(y+h, size), x:min(x+w, size)] = intensity

    # Add some circular features
    for _ in range(10):
        cx = np.random.randint(10, size-10)
        cy = np.random.randint(10, size-10)
        r = np.random.randint(3, 10)
        yy, xx = np.ogrid[-cy:size-cy, -cx:size-cx]
        mask = xx*xx + yy*yy <= r*r
        img[mask] = np.random.randint(150, 255)

    # Smooth slightly
    img = gaussian_filter(img, sigma=0.5)

    return img


def degrade_image(clean, scale=2, blur_sigma=1.0, speckle_var=0.02, noise_sigma=5.0):
    """Apply degradation: blur + downsample + speckle + Gaussian noise."""
    # Blur
    blurred = gaussian_filter(clean, sigma=blur_sigma)

    # Downsample
    lr = zoom(blurred, 1.0/scale, order=3)

    # Speckle noise (multiplicative)
    speckle = np.random.randn(*lr.shape).astype(np.float32) * np.sqrt(speckle_var)
    lr = lr * (1 + speckle)

    # Additive Gaussian noise
    noise = np.random.randn(*lr.shape).astype(np.float32) * noise_sigma
    lr = lr + noise

    return lr


def main():
    output_dir = Path('sample_inputs')
    gt_dir = Path('sample_outputs') / 'ground_truth'

    output_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Also create train/val structure for pipeline testing
    for split in ['train', 'val']:
        (Path('data/raw') / split / 'input').mkdir(parents=True, exist_ok=True)
        (Path('data/raw') / split / 'target').mkdir(parents=True, exist_ok=True)

    print("Generating synthetic semiconductor test data...")

    # Generate 256x256 GT -> 128x128 degraded
    for i in range(10):
        gt = generate_synthetic_semiconductor_image(size=256, seed=i)
        degraded = degrade_image(gt, scale=2)

        gt_uint8 = np.clip(gt, 0, 255).astype(np.uint8)
        degraded_uint8 = np.clip(degraded, 0, 255).astype(np.uint8)

        Image.fromarray(gt_uint8).save(gt_dir / f"img_{i:03d}.png")
        Image.fromarray(degraded_uint8).save(output_dir / f"img_{i:03d}.png")

        # First 7 for training, last 3 for validation
        if i < 7:
            Image.fromarray(degraded_uint8).save(
                Path('data/raw/train/input') / f"img_{i:03d}.png")
            Image.fromarray(gt_uint8).save(
                Path('data/raw/train/target') / f"img_{i:03d}.png")
        else:
            Image.fromarray(degraded_uint8).save(
                Path('data/raw/val/input') / f"img_{i:03d}.png")
            Image.fromarray(gt_uint8).save(
                Path('data/raw/val/target') / f"img_{i:03d}.png")

    # Generate 512x512 GT -> 256x256 degraded
    for i in range(5):
        gt = generate_synthetic_semiconductor_image(size=512, seed=100+i)
        degraded = degrade_image(gt, scale=2)

        gt_uint8 = np.clip(gt, 0, 255).astype(np.uint8)
        degraded_uint8 = np.clip(degraded, 0, 255).astype(np.uint8)

        Image.fromarray(gt_uint8).save(gt_dir / f"img_512_{i:03d}.png")
        Image.fromarray(degraded_uint8).save(output_dir / f"img_512_{i:03d}.png")

    print(f"Generated {10 + 5} synthetic image pairs")
    print(f"  Sample inputs:  {output_dir}")
    print(f"  Ground truth:   {gt_dir}")
    print(f"  Training set:   data/raw/train/ (7 pairs)")
    print(f"  Validation set: data/raw/val/ (3 pairs)")
    print("\nNOTE: These are SYNTHETIC images for pipeline validation only.")
    print("Replace with real KLA dataset for actual training and evaluation.")


if __name__ == '__main__':
    main()
