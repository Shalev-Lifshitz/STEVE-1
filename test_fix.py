#!/usr/bin/env python
"""Quick test to verify observation format fix"""
import sys
sys.path.insert(0, '/home/neo/MineCLIP')

import numpy as np
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
from steve1.VPT.agent import resize_image, AGENT_RESOLUTION

print("Testing observation pipeline...")
print(f"Target resolution: {AGENT_RESOLUTION}")

# Create wrapper
print("\n1. Creating MineDojo wrapper...")
wrapper = MineDojoToMineRLWrapper(image_size=(640, 360))

# Reset to get observation
print("2. Resetting environment (this will take 5-10 min for Minecraft compilation)...")
obs = wrapper.reset()

print(f"3. Observation from wrapper: shape={obs['pov'].shape}, dtype={obs['pov'].dtype}")
print(f"   Format: {'HWC' if obs['pov'].shape[2] == 3 else 'CHW or unknown'}")

# Test resize
print(f"\n4. Testing resize_image...")
resized = resize_image(obs['pov'], AGENT_RESOLUTION)
print(f"   After resize: shape={resized.shape}")
print(f"   Format: {'HWC' if resized.shape[2] == 3 else 'CHW or unknown'}")

# Test transpose
print(f"\n5. Testing transpose to CHW...")
img_chw = np.transpose(resized, (2, 0, 1))
print(f"   After transpose: shape={img_chw.shape}")
print(f"   Format: {'CHW' if img_chw.shape[0] == 3 else 'HWC or unknown'}")

# Test batch dimension
print(f"\n6. Adding batch dimension...")
batched = img_chw[None]
print(f"   Final shape: {batched.shape}")
print(f"   Expected: (1, 3, {AGENT_RESOLUTION[1]}, {AGENT_RESOLUTION[0]})")

if batched.shape == (1, 3, AGENT_RESOLUTION[1], AGENT_RESOLUTION[0]):
    print("\n✓ SUCCESS! Observation format pipeline is correct!")
else:
    print(f"\n✗ FAILED! Got {batched.shape} instead of (1, 3, {AGENT_RESOLUTION[1]}, {AGENT_RESOLUTION[0]})")

wrapper.close()
