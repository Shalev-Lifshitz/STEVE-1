#!/usr/bin/env python
"""Simple test of MineDojo wrapper"""
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
import numpy as np

# Create and reset wrapper
print("Creating MineDojo wrapper...")
wrapper = MineDojoToMineRLWrapper(image_size=(640, 360))

print("Resetting environment...")
obs = wrapper.reset()
print(f'✓ Environment reset successful')
print(f'  Observation shape: {obs["pov"].shape}')

# Create proper action
action = {}
for k in wrapper.action_space.spaces.keys():
    if k == 'camera':
        action[k] = np.array([0.0, 0.0], dtype=np.float32)
    else:
        action[k] = 0

action['forward'] = 1

print('\nExecuting step with forward=1...')
obs, reward, done, info = wrapper.step(action)
print(f'✓ Step successful!')
print(f'  Reward: {reward}')
print(f'  Done: {done}')
print(f'  Observation shape: {obs["pov"].shape}')

wrapper.close()
print('\n✓ ALL TESTS PASSED! Environment working perfectly!')
