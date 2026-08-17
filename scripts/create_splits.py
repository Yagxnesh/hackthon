"""
Create a trustworthy train/validation/OOD split using structural clustering.
Prevents data leakage by ensuring similar structures stay in the same split.
"""

import os
import shutil
import argparse
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm


def extract_features(img_path):
    """Extract simple structural features (downsampled image + histogram)."""
    if img_path.suffix.lower() == '.npy':
        img = np.load(img_path)
    else:
        img = np.array(Image.open(img_path))
        
    if img.ndim == 3:
        img = img.mean(axis=2)
    
    # 1. Downsampled structure (captures global geometry)
    small = cv2.resize(img.astype(np.float32), (16, 16))
    
    # 2. Intensity histogram (captures contrast/brightness profile)
    hist, _ = np.histogram(img, bins=16, range=(0, 255))
    hist = hist.astype(np.float32) / hist.sum()
    
    # Combine
    features = np.concatenate([small.flatten() / 255.0, hist * 2.0])
    return features


def create_splits(data_dir, output_dir, n_clusters=20):
    """Cluster images and create splits."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    
    input_dir = data_dir / 'input'
    target_dir = data_dir / 'target'
    
    files = sorted(list(input_dir.glob('*.png')) + list(input_dir.glob('*.tif')) + list(input_dir.glob('*.npy')))
    
    if not files:
        print(f"No images found in {input_dir}")
        return
        
    print(f"Found {len(files)} images. Extracting features for clustering...")
    
    features = []
    valid_files = []
    
    for f in tqdm(files):
        try:
            feat = extract_features(f)
            features.append(feat)
            valid_files.append(f)
        except Exception as e:
            print(f"Failed to process {f.name}: {e}")
            
    X = np.vstack(features)
    
    print(f"Clustering into {n_clusters} structural groups...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)
    
    # Analyze clusters
    cluster_counts = {i: np.sum(clusters == i) for i in range(n_clusters)}
    
    # Assign clusters to splits
    # Target: ~80% Train, ~10% ID-Val, ~10% OOD-Val
    # We select specific clusters purely for OOD to test generalization
    
    # Sort clusters by size
    sorted_clusters = sorted(cluster_counts.keys(), key=lambda x: cluster_counts[x])
    
    train_clusters = []
    id_val_clusters = []
    ood_val_clusters = []
    
    # Pick a distinct mid-sized cluster for OOD
    ood_c = sorted_clusters[n_clusters // 2]
    ood_val_clusters.append(ood_c)
    
    # Distribute the rest
    for c in sorted_clusters:
        if c in ood_val_clusters:
            continue
            
        # For the remaining clusters, we split the files WITHIN the cluster 90/10 for Train/ID-Val
        # This ensures ID-Val covers the same structures as Train
        train_clusters.append(c)
        
    # Create directories
    for split in ['train', 'val_id', 'val_ood']:
        for subdir in ['input', 'target']:
            (output_dir / split / subdir).mkdir(parents=True, exist_ok=True)
            
    print("\nDistributing files...")
    np.random.seed(42)
    
    counts = {'train': 0, 'val_id': 0, 'val_ood': 0}
    
    for idx, f in enumerate(tqdm(valid_files)):
        c = clusters[idx]
        stem = f.name
        
        inp_src = input_dir / stem
        tgt_src = target_dir / stem
        
        if c in ood_val_clusters:
            split = 'val_ood'
        else:
            # 90% train, 10% ID-Val within this structure type
            if np.random.rand() < 0.1:
                split = 'val_id'
            else:
                split = 'train'
                
        if inp_src.exists() and tgt_src.exists():
            # Copy files (using shutil to avoid OS specific copy issues)
            shutil.copy2(inp_src, output_dir / split / 'input' / stem)
            shutil.copy2(tgt_src, output_dir / split / 'target' / stem)
            counts[split] += 1
            
    print("\nSplit Complete:")
    print(f"  Train:     {counts['train']} images")
    print(f"  ID-Val:    {counts['val_id']} images")
    print(f"  OOD-Val:   {counts['val_ood']} images (Cluster {ood_val_clusters[0]})")
    
    # Update config
    print("\nNOTE: Remember to update configs/train.yaml to use data/raw/train and data/raw/val_id")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/raw/all_real_data')
    parser.add_argument('--output_dir', default='data/raw')
    parser.add_argument('--clusters', type=int, default=20)
    args = parser.parse_args()
    
    create_splits(args.data_dir, args.output_dir, args.clusters)
