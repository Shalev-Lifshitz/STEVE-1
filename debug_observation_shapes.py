#!/usr/bin/env python
"""Debug observation format through the entire pipeline"""
import sys
sys.path.insert(0, '/home/neo/MineCLIP')

import numpy as np
import torch
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
from steve1.VPT.agent import resize_image, AGENT_RESOLUTION

print("=== Observation Format Debugging ===\n")

# Step 1: Create wrapper and get observation
print("Step 1: Creating MineDojo wrapper...")
wrapper = MineDojoToMineRLWrapper(image_size=(640, 360))
print("Step 2: Resetting environment...")
obs = wrapper.reset()

print(f"\n✓ Raw observation from wrapper:")
print(f"  Shape: {obs['pov'].shape}")
print(f"  Type: {obs['pov'].dtype}")
print(f"  Format: {'HWC' if obs['pov'].shape[2] == 3 else 'CHW or unknown'}")

# Step 2: Resize (like agent does)
print(f"\nStep 3: Resizing to {AGENT_RESOLUTION}...")
img_hwc = resize_image(obs['pov'], AGENT_RESOLUTION)
print(f"✓ After resize:")
print(f"  Shape: {img_hwc.shape}")
print(f"  Format: {'HWC' if img_hwc.shape[2] == 3 else 'CHW or unknown'}")

# Step 3: Transpose to CHW
print(f"\nStep 4: Transposing HWC → CHW...")
img_chw = np.transpose(img_hwc, (2, 0, 1))
print(f"✓ After transpose:")
print(f"  Shape: {img_chw.shape}")
print(f"  Format: {'CHW' if img_chw.shape[0] == 3 else 'HWC or unknown'}")

# Step 4: Add batch dimension
print(f"\nStep 5: Adding batch dimension...")
agent_input = img_chw[None]
print(f"✓ After batch dimension:")
print(f"  Shape: {agent_input.shape}")
print(f"  Expected: (1, 3, {AGENT_RESOLUTION[1]}, {AGENT_RESOLUTION[0]})")

#  Step 5: Convert to tensor
print(f"\nStep 6: Converting to PyTorch tensor...")
tensor_input = torch.from_numpy(agent_input)
print(f"✓ PyTorch tensor:")
print(f"  Shape: {tensor_input.shape}")
print(f"  Device: {tensor_input.device}")

# Step 6: Duplicate for classifier-free guidance (CFG)
print(f"\nStep 7: Simulating CFG (batch_size=2)...")
cfg_input = torch.cat([tensor_input, tensor_input], dim=0)
print(f"✓ CFG input:")
print(f"  Shape: {cfg_input.shape}")
print(f"  Expected: (2, 3, {AGENT_RESOLUTION[1]}, {AGENT_RESOLUTION[0]})")

# Final verification
print("\n=== VERIFICATION ===")
if cfg_input.shape == (2, 3, AGENT_RESOLUTION[1], AGENT_RESOLUTION[0]):
    print("✅ SUCCESS! Observation format is CORRECT!")
    print(f"   Final shape: {cfg_input.shape} ✓")
else:
    print(f"❌ FAILED! Got shape {cfg_input.shape}")
    print(f"   Expected: (2, 3, {AGENT_RESOLUTION[1]}, {AGENT_RESOLUTION[0]})")

wrapper.close()
