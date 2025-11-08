#!/usr/bin/env python
"""
MineStudio Integration Test for STEVE-1

This script tests the full integration of MineStudio with STEVE-1:
- Environment creation
- Observation format
- Action execution
- Model compatibility

Run this after test_minestudio_basic.py passes.
"""

import sys
import numpy as np
import torch


def test_environment_creation():
    """Test that we can create a MineStudio environment."""
    print("=" * 60)
    print("Testing Environment Creation")
    print("=" * 60)
    print()

    try:
        from steve1.utils.minestudio_wrapper import make_minestudio_env
        from steve1.VPT.agent import ENV_KWARGS

        print("Creating MineStudio environment...")
        print(f"Resolution: {ENV_KWARGS.get('resolution', [640, 360])}")

        env = make_minestudio_env(**ENV_KWARGS)
        print("✓ Environment created successfully")

        return env
    except Exception as e:
        print(f"✗ Failed to create environment: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_environment_reset(env):
    """Test environment reset."""
    print()
    print("Testing environment reset...")

    try:
        obs = env.reset()
        print("✓ Environment reset successful")

        # Check observation format
        if isinstance(obs, dict) and 'pov' in obs:
            print(f"✓ Observation is dict with 'pov' key")
            pov = obs['pov']
            print(f"  POV shape: {pov.shape}")
            print(f"  POV dtype: {pov.dtype}")

            # Verify CHW format (channels, height, width)
            if len(pov.shape) == 3 and pov.shape[0] in [1, 3, 4]:
                print(f"✓ POV is in CHW format (channels={pov.shape[0]})")
            else:
                print(f"✗ POV is not in CHW format: {pov.shape}")
                return False
        else:
            print(f"✗ Observation format unexpected: {type(obs)}")
            if isinstance(obs, dict):
                print(f"  Keys: {obs.keys()}")
            return False

        return True
    except Exception as e:
        print(f"✗ Reset failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_environment_step(env):
    """Test environment step with actions."""
    print()
    print("Testing environment step...")

    try:
        # Create a simple action (do nothing)
        action = {
            'camera': np.array([0.0, 0.0], dtype=np.float32),
            'forward': 0,
            'back': 0,
            'left': 0,
            'right': 0,
            'jump': 0,
            'sneak': 0,
            'sprint': 0,
            'attack': 0,
            'use': 0,
            'drop': 0,
        }

        print("Executing step with no-op action...")
        obs, reward, done, info = env.step(action)
        print("✓ Step executed successfully")
        print(f"  Reward: {reward}")
        print(f"  Done: {done}")

        # Test action: walk forward
        print()
        print("Testing walk forward action...")
        action['forward'] = 1

        obs, reward, done, info = env.step(action)
        print("✓ Walk forward action executed")

        return True
    except Exception as e:
        print(f"✗ Step failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multiple_steps(env):
    """Test multiple steps to ensure stability."""
    print()
    print("Testing 10 consecutive steps...")

    try:
        action = {
            'camera': np.array([0.0, 0.0], dtype=np.float32),
            'forward': 1,
            'back': 0,
            'left': 0,
            'right': 0,
            'jump': 0,
            'sneak': 0,
            'sprint': 0,
            'attack': 0,
            'use': 0,
            'drop': 0,
        }

        for i in range(10):
            obs, reward, done, info = env.step(action)
            if done:
                print(f"  Episode ended at step {i+1}")
                break

        print(f"✓ Completed 10 steps successfully")
        return True
    except Exception as e:
        print(f"✗ Multiple steps failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_observation_to_tensor(env):
    """Test converting observation to PyTorch tensor."""
    print()
    print("Testing observation to PyTorch tensor conversion...")

    try:
        obs = env.reset()
        pov = obs['pov']

        # Convert to tensor
        tensor = torch.from_numpy(pov).float()
        print(f"✓ Converted to tensor: {tensor.shape}, dtype={tensor.dtype}")

        # Normalize to [0, 1]
        normalized = tensor / 255.0
        print(f"✓ Normalized tensor: min={normalized.min():.3f}, max={normalized.max():.3f}")

        # Add batch dimension
        batched = normalized.unsqueeze(0)
        print(f"✓ Added batch dimension: {batched.shape}")

        return True
    except Exception as e:
        print(f"✗ Tensor conversion failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_action_space_compatibility(env):
    """Test that action space matches expectations."""
    print()
    print("Testing action space compatibility...")

    try:
        action_space = env.action_space
        print(f"Action space type: {type(action_space)}")

        expected_keys = [
            'camera', 'forward', 'back', 'left', 'right',
            'jump', 'sneak', 'sprint', 'attack', 'use', 'drop'
        ]

        for key in expected_keys:
            if key in action_space.spaces:
                print(f"✓ Action '{key}' present")
            else:
                print(f"✗ Action '{key}' missing")
                return False

        return True
    except Exception as e:
        print(f"✗ Action space check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all integration tests."""
    print()
    print("MineStudio Integration Test for STEVE-1")
    print()

    # Create environment
    env = test_environment_creation()
    if env is None:
        print()
        print("✗ Failed to create environment. Cannot continue tests.")
        return 1

    # Run tests
    results = []
    results.append(("Environment reset", test_environment_reset(env)))
    results.append(("Environment step", test_environment_step(env)))
    results.append(("Multiple steps", test_multiple_steps(env)))
    results.append(("Observation to tensor", test_observation_to_tensor(env)))
    results.append(("Action space compatibility", test_action_space_compatibility(env)))

    # Cleanup
    print()
    print("Cleaning up...")
    env.close()
    print("✓ Environment closed")

    # Summary
    print()
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    print()
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print()
        print("All integration tests passed! ✓")
        print()
        print("Next steps:")
        print("1. Run performance benchmark: python benchmark_minestudio.py")
        print("2. Run demo with agent: python demo_walk_forward.py")
        return 0
    else:
        print()
        print("Some tests failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
