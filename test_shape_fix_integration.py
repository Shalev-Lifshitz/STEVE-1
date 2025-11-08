#!/usr/bin/env python
"""Integration test for shape fix - runs agent for 3 steps"""
import sys
sys.path.insert(0, '/home/neo/MineCLIP')

import torch
import numpy as np
from steve1.config import DEVICE
from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env

print("=" * 80)
print("STEVE-1 Shape Fix Integration Test")
print("=" * 80)

# Test parameters
in_model = 'data/weights/vpt/2x.model'
in_weights = 'data/weights/steve1/steve1.weights'
seed = 42
cond_scale = 6.0
test_steps = 3

print(f"\nConfiguration:")
print(f"  Model: {in_model}")
print(f"  Weights: {in_weights}")
print(f"  Device: {DEVICE}")
print(f"  Cond Scale: {cond_scale}")
print(f"  Test Steps: {test_steps}")

print("\n[1/3] Loading agent and environment...")
print("      (MineDojo startup takes 5-10 minutes for Minecraft compilation)")

try:
    agent, mineclip, env = load_mineclip_agent_env(
        in_model, in_weights, seed, cond_scale, use_minestudio=False
    )
    print("✓ Agent and environment loaded successfully")
except Exception as e:
    print(f"❌ Failed to load agent: {e}")
    sys.exit(1)

print("\n[2/3] Resetting environment and getting first observation...")
try:
    obs = env.reset()
    if seed is not None:
        env.seed(seed)
    print(f"✓ Environment reset, observation shape: {obs['pov'].shape}")
except Exception as e:
    print(f"❌ Failed to reset environment: {e}")
    env.close()
    sys.exit(1)

print("\n[3/3] Running agent for 3 steps to test shape pipeline...")
print("\nExpected shape flow:")
print("  1. obs['pov'] from env: (360, 640, 3) HWC")
print("  2. After resize: (128, 128, 3) HWC")
print("  3. After batch dim: (1, 128, 128, 3) BHWC")
print("  4. After CFG: (2, 128, 128, 3) BHWC")
print("  5. After time dim: (2, 1, 128, 128, 3) BTHWC")
print("  6. ImpalaCNN reshape: (2, 128, 128, 3) B*T,H,W,C")
print("  7. ImpalaCNN transpose: (2, 3, 128, 128) B*T,C,H,W ✓")

# Create test prompt embedding
prompt_text = "test"
try:
    with torch.no_grad():
        prompt_embed = mineclip.encode_text([prompt_text])
        if isinstance(prompt_embed, torch.Tensor):
            prompt_embed = prompt_embed.cpu().numpy()
        prompt_embed = prompt_embed[0]  # Get first (and only) embedding
    print(f"\n✓ Created test prompt embedding: {prompt_embed.shape}")
except Exception as e:
    print(f"❌ Failed to create prompt embedding: {e}")
    env.close()
    sys.exit(1)

success = True
for step in range(test_steps):
    try:
        print(f"\nStep {step + 1}/{test_steps}:")
        print(f"  Input obs shape: {obs['pov'].shape}")

        # This is where the shape transformation happens
        with torch.cuda.amp.autocast():
            minerl_action = agent.get_action(obs, prompt_embed)

        print(f"  ✓ Action computed successfully")

        # Execute action
        obs, reward, done, info = env.step(minerl_action)
        print(f"  ✓ Step completed, new obs shape: {obs['pov'].shape}")

        if done:
            print("  Episode ended, resetting...")
            obs = env.reset()

    except Exception as e:
        print(f"\n❌ ERROR at step {step + 1}: {e}")
        print(f"\nError type: {type(e).__name__}")
        import traceback
        print("\nFull traceback:")
        traceback.print_exc()
        success = False
        break

# Cleanup
env.close()

print("\n" + "=" * 80)
if success:
    print("✅ SUCCESS! Shape fix works correctly!")
    print("   All 3 steps completed without shape errors")
    print("=" * 80)
    sys.exit(0)
else:
    print("❌ FAILED! Shape error still present")
    print("=" * 80)
    sys.exit(1)
