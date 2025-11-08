#!/usr/bin/env python
"""Debug test to find exactly where MineDojo hangs"""
import os
import sys
import time
import logging
import numpy as np

# Enable verbose MineDojo logging
os.environ['MINEDOJO_DEBUG_LOG'] = '1'
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper

print("=" * 80)
print("MineDojo Debug Test - Finding Step Timeout Issue")
print("=" * 80)

try:
    print("\n[1/4] Creating MineDojo wrapper...")
    start_time = time.time()
    wrapper = MineDojoToMineRLWrapper(image_size=(640, 360))
    print(f"✓ Wrapper created in {time.time() - start_time:.2f}s")

    print("\n[2/4] Resetting environment (this may take 1-2 min on first run)...")
    start_time = time.time()
    obs = wrapper.reset()
    print(f"✓ Reset completed in {time.time() - start_time:.2f}s")
    print(f"  Observation shape: {obs['pov'].shape}")

    # Create a simple forward action
    print("\n[3/4] Creating action...")
    action = {}
    for k in wrapper.action_space.spaces.keys():
        if k == 'camera':
            action[k] = np.array([0.0, 0.0], dtype=np.float32)
        else:
            action[k] = 0
    action['forward'] = 1
    print(f"  Action keys: {list(action.keys())[:5]}... (total: {len(action)})")

    print("\n[4/4] Executing step (THIS IS WHERE IT HANGS)...")
    print("  Sending action to Minecraft Java process...")
    start_time = time.time()

    # This is where the timeout occurs
    obs, reward, done, info = wrapper.step(action)

    print(f"✓ Step completed in {time.time() - start_time:.2f}s")
    print(f"  Reward: {reward}")
    print(f"  Done: {done}")
    print(f"  Observation shape: {obs['pov'].shape}")

    print("\n[5/5] Cleanup...")
    wrapper.close()

    print("\n" + "=" * 80)
    print("✓ ALL TESTS PASSED!")
    print("=" * 80)

except KeyboardInterrupt:
    print("\n\n⚠ Interrupted by user")
    sys.exit(1)
except Exception as e:
    print(f"\n\n✗ ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
