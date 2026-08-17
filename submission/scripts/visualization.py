"""
Visualization tools for semiconductor image restoration.
Generates side-by-side comparisons with zoomed-in patches.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from typing import Optional, Tuple


def _add_zoomed_patch(ax, img, center_y, center_x, patch_size, zoom_factor=2, loc='lower right'):
    """Add a zoomed-in patch to the image axis."""
    h, w = img.shape
    
    # Define patch boundaries
    y1 = max(0, center_y - patch_size // 2)
    y2 = min(h, y1 + patch_size)
    x1 = max(0, center_x - patch_size // 2)
    x2 = min(w, x1 + patch_size)
    
    # Adjust if patch hits boundary
    if y2 - y1 < patch_size: y1 = max(0, y2 - patch_size)
    if x2 - x1 < patch_size: x1 = max(0, x2 - patch_size)
    
    # Draw rectangle on original image
    rect = Rectangle((x1, y1), patch_size, patch_size, linewidth=1.5, edgecolor='red', facecolor='none')
    ax.add_patch(rect)
    
    # Extract patch
    patch = img[y1:y2, x1:x2]
    
    # Setup inset axis
    # Location logic based on 'loc'
    inset_size = 0.3  # 30% of image size
    if loc == 'lower right':
        bounds = [0.95 - inset_size, 0.05, inset_size, inset_size]
    elif loc == 'lower left':
        bounds = [0.05, 0.05, inset_size, inset_size]
    elif loc == 'upper right':
        bounds = [0.95 - inset_size, 0.95 - inset_size, inset_size, inset_size]
    elif loc == 'upper left':
        bounds = [0.05, 0.95 - inset_size, inset_size, inset_size]
        
    axins = ax.inset_axes(bounds)
    axins.imshow(patch, cmap='gray')
    axins.axis('off')
    
    # Add border to inset
    for spine in axins.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(1.5)


def generate_comparison_plot(
    input_img: np.ndarray,
    target_img: Optional[np.ndarray],
    pred_img: np.ndarray,
    save_path: str,
    metrics: Optional[dict] = None,
    zoom_center: Optional[Tuple[int, int]] = None,
    zoom_size: int = 64
):
    """
    Generate a visual comparison plot.
    
    Args:
        input_img: Low-res degraded input
        target_img: High-res ground truth (optional)
        pred_img: High-res predicted output
        save_path: Path to save the visualization
        metrics: Dictionary of metric values to display
        zoom_center: (y, x) coordinates for zoomed patch
        zoom_size: Size of the zoomed patch
    """
    num_cols = 3 if target_img is not None else 2
    fig, axes = plt.subplots(1, num_cols, figsize=(5 * num_cols, 5.5))
    
    # Prepare axes
    if num_cols == 2:
        ax_in, ax_pred = axes
        ax_gt = None
    else:
        ax_in, ax_gt, ax_pred = axes
        
    # Auto-detect zoom center if not provided
    if zoom_center is None:
        h, w = pred_img.shape
        zoom_center = (h // 2, w // 2)
        
    # Upsample input for visualization comparison (using nearest)
    if input_img.shape != pred_img.shape:
        import cv2
        input_viz = cv2.resize(input_img, (pred_img.shape[1], pred_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        input_viz = input_img.copy()

    # Plot Input
    ax_in.imshow(input_viz, cmap='gray')
    ax_in.set_title(f"Input (Degraded)\n{input_img.shape[0]}×{input_img.shape[1]}")
    ax_in.axis('off')
    _add_zoomed_patch(ax_in, input_viz, zoom_center[0], zoom_center[1], zoom_size)
    
    # Plot GT
    if ax_gt is not None:
        ax_gt.imshow(target_img, cmap='gray')
        ax_gt.set_title(f"Ground Truth\n{target_img.shape[0]}×{target_img.shape[1]}")
        ax_gt.axis('off')
        _add_zoomed_patch(ax_gt, target_img, zoom_center[0], zoom_center[1], zoom_size)
        
    # Plot Prediction
    ax_pred.imshow(pred_img, cmap='gray')
    title_pred = f"SemiNAFNet Output\n{pred_img.shape[0]}×{pred_img.shape[1]}"
    if metrics:
        metrics_str = " | ".join([f"{k}: {v:.2f}" for k, v in metrics.items() if k in ['psnr', 'ssim']])
        title_pred += f"\n{metrics_str}"
    ax_pred.set_title(title_pred)
    ax_pred.axis('off')
    _add_zoomed_patch(ax_pred, pred_img, zoom_center[0], zoom_center[1], zoom_size)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
