"""Quick sanity check for the model and loss functions."""
import sys
sys.path.insert(0, '.')

import torch
from models.restoration_model import build_model
from models.losses import build_loss

# Build model
model = build_model()
info = model.get_model_info()
print(f"Model info: {info}")

# Test forward pass on GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
model = model.to(device)

# Test 128x128 -> 256x256
x = torch.randn(1, 1, 128, 128, device=device)
with torch.no_grad():
    out = model(x)
print(f"Input: {x.shape} -> Output: {out.shape}")
assert out.shape == (1, 1, 256, 256), f"Expected (1,1,256,256), got {out.shape}"

# Test 256x256 -> 512x512
x2 = torch.randn(1, 1, 256, 256, device=device)
with torch.no_grad():
    out2 = model(x2)
print(f"Input: {x2.shape} -> Output: {out2.shape}")
assert out2.shape == (1, 1, 512, 512), f"Expected (1,1,512,512), got {out2.shape}"

# Test losses
criterion = build_loss().to(device)
target = torch.randn_like(out)
losses = criterion(out, target, x)
for k, v in losses.items():
    print(f"  Loss [{k}]: {v.item():.6f}")

# Test batch
x_batch = torch.randn(4, 1, 128, 128, device=device)
with torch.no_grad():
    out_batch = model(x_batch)
print(f"Batch: {x_batch.shape} -> {out_batch.shape}")

print("\nALL TESTS PASSED!")
