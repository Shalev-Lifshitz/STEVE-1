#!/usr/bin/env python
"""Test the shape fix for ImpalaCNN"""
import sys
sys.path.insert(0, '/home/neo/MineCLIP')

import torch as th
import numpy as np

# Test the shape transformation through the pipeline
print("=== Testing Shape Transformation Pipeline ===\n")

# 1. Start with HWC format (from resize_image)
img_hwc = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
print(f"1. After resize_image (HWC): {img_hwc.shape}")

# 2. Add batch dimension (keep HWC)
img_bhwc = img_hwc[None]
print(f"2. After batch dim (B,H,W,C): {img_bhwc.shape}")

# 3. Convert to tensor
img_tensor = th.from_numpy(img_bhwc)
print(f"3. As tensor (B,H,W,C): {img_tensor.shape}")

# 4. CFG duplication
img_cfg = th.cat([img_tensor, img_tensor], dim=0)
print(f"4. After CFG duplication (2B,H,W,C): {img_cfg.shape}")

# 5. Add time dimension
img_with_time = img_cfg.unsqueeze(1)
print(f"5. After time dimension (B,T,H,W,C): {img_with_time.shape}")

# 6. Simulate ImpalaCNN processing
b, t = img_with_time.shape[:-3]
print(f"\n6. ImpalaCNN extracts b={b}, t={t}")
print(f"   Last 3 dims (H,W,C): {img_with_time.shape[-3:]}")

# 7. Reshape to (B*T, H, W, C)
img_reshaped = img_with_time.reshape(b * t, *img_with_time.shape[-3:])
print(f"7. After reshape (B*T,H,W,C): {img_reshaped.shape}")

# 8. Transpose BHWC -> BCHW
# Expected output: (2, 3, 128, 128)
expected_shape = th.Size([2, 3, 128, 128])
print(f"\n8. Expected after transpose to BCHW: {expected_shape}")

# Verify the transpose would work correctly
from steve1.VPT.lib import misc
img_transposed = misc.transpose(img_reshaped, "bhwc", "bchw")
print(f"   Actual after transpose: {img_transposed.shape}")

if img_transposed.shape == expected_shape:
    print("\n✅ SUCCESS! Shape transformation is correct")
    print("   Format: (B*T, C, H, W) = (2, 3, 128, 128)")
else:
    print(f"\n❌ FAILED! Got {img_transposed.shape}")
