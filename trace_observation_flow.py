#!/usr/bin/env python
"""Trace observation format through the exact code path"""
import sys
sys.path.insert(0, '/home/neo/MineCLIP')

import numpy as np
import torch as th
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
from steve1.VPT.agent import resize_image, AGENT_RESOLUTION

print("=== Tracing Observation Flow ===\n")

# Step 1: Create environment and get observation
print("Step 1: Creating MineDojo environment...")
env = MineDojoToMineRLWrapper(image_size=(640, 360))
obs = env.reset()

print(f"✓ Wrapper observation shape: {obs['pov'].shape}")
print(f"  Format: {'HWC' if obs['pov'].shape[2] == 3 else 'CHW'}\n")

# Step 2: Simulate what _env_obs_to_agent does
print("Step 2: Simulating _env_obs_to_agent method...")
minerl_obs = obs
print(f"  Input pov shape: {minerl_obs['pov'].shape}")

# This is what resize_image does
img_hwc = resize_image(minerl_obs["pov"], AGENT_RESOLUTION)
print(f"  After resize_image: {img_hwc.shape}")

# This is the transpose that should happen
img_chw = np.transpose(img_hwc, (2, 0, 1))
print(f"  After transpose (2,0,1): {img_chw.shape}")

# Add batch dimension
agent_input_np = img_chw[None]
print(f"  After [None] batch dim: {agent_input_np.shape}")

# Convert to tensor
agent_input_tensor = th.from_numpy(agent_input_np)
print(f"  After torch.from_numpy: {agent_input_tensor.shape}")

# Simulate CFG (batch_size=2)
print("\nStep 3: Simulating CFG duplication...")
cfg_input = th.cat([agent_input_tensor, agent_input_tensor], dim=0)
print(f"  After CFG cat: {cfg_input.shape}")
print(f"  Expected: torch.Size([2, 3, 128, 128])")

if cfg_input.shape == th.Size([2, 3, 128, 128]):
    print("\n✅ SUCCESS! Shape is correct!")
else:
    print(f"\n❌ FAILED! Got {cfg_input.shape}")

env.close()
