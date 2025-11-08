#!/usr/bin/env python
"""Test MineDojo wrapper with multiple sequential steps"""
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
import numpy as np

print("=" * 80)
print("Multi-Step MineDojo Test")
print("=" * 80)

# Create wrapper
print("\n[1/3] Creating wrapper...")
wrapper = MineDojoToMineRLWrapper(image_size=(640, 360))

# Reset environment
print("[2/3] Resetting environment...")
obs = wrapper.reset()
print(f"✓ Reset successful, observation shape: {obs['pov'].shape}")

# Run 20 steps with different actions
print(f"\n[3/3] Running 20 steps...")
actions_to_test = [
    ('forward', 1),
    ('jump', 1),
    ('forward + jump', {'forward': 1, 'jump': 1}),
    ('camera right', {'camera': np.array([5.0, 0.0], dtype=np.float32)}),
    ('camera up', {'camera': np.array([0.0, 5.0], dtype=np.float32)}),
    ('attack', {'attack': 1}),
    ('sprint + forward', {'sprint': 1, 'forward': 1}),
    ('left', {'left': 1}),
    ('right', {'right': 1}),
    ('back', {'back': 1}),
]

for i in range(20):
    # Create base action
    action = {}
    for k in wrapper.action_space.spaces.keys():
        if k == 'camera':
            action[k] = np.array([0.0, 0.0], dtype=np.float32)
        else:
            action[k] = 0

    # Apply test action
    action_idx = i % len(actions_to_test)
    action_name, action_values = actions_to_test[action_idx]

    if isinstance(action_values, dict):
        action.update(action_values)
    else:
        action[action_name] = action_values

    # Execute step
    obs, reward, done, info = wrapper.step(action)

    print(f"  Step {i+1:2d}: {action_name:20s} - obs shape: {obs['pov'].shape}, done: {done}")

    if done:
        print("    Episode ended, resetting...")
        obs = wrapper.reset()

print(f"\n✓ Completed 20 steps successfully!")

# Cleanup
wrapper.close()
print("\n" + "=" * 80)
print("✓ ALL TESTS PASSED! Minecraft environment fully operational!")
print("=" * 80)
