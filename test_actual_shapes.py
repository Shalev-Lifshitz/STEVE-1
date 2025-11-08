#!/usr/bin/env python
"""Test the actual shapes being created by _env_obs_to_agent"""
import sys
sys.path.insert(0, '/home/neo/MineCLIP')

import numpy as np
import torch
from steve1.MineRLConditionalAgent import MineRLConditionalAgent
from steve1.config import DEVICE

# Load a minimal agent just to test the observation conversion
agent = MineRLConditionalAgent(
    device=DEVICE,
    policy_kwargs=None,
    pi_head_kwargs=None,
    model_path='data/weights/vpt/2x.model',
    weights_path='data/weights/steve1/steve1.weights',
    cond_scale=6.0
)

# Create a test observation (HWC format from wrapper)
test_obs = {
    'pov': np.random.randint(0, 256, (640, 360, 3), dtype=np.uint8)
}

# Create dummy goal embed
goal_embed = np.random.randn(512).astype(np.float32)

print("=== Testing _env_obs_to_agent ===\n")
print(f"Input observation shape: {test_obs['pov'].shape}")
print(f"Input format: HWC\n")

# Call the conversion method
agent_obs = agent._env_obs_to_agent(test_obs, goal_embed)

print(f"Output agent observation:")
print(f"  img shape: {agent_obs['img'].shape}")
print(f"  img device: {agent_obs['img'].device}")
print(f"  mineclip_embed shape: {agent_obs['mineclip_embed'].shape}")
print(f"\n✓ Expected img shape: torch.Size([1, 128, 128, 3]) - HWC format")

if agent_obs['img'].shape == torch.Size([1, 128, 128, 3]):
    print("✅ SUCCESS! Shape is correct (HWC format for ImpalaCNN)")
else:
    print(f"❌ FAILED! Got {agent_obs['img'].shape}")
