#!/usr/bin/env python3
"""
Test script to verify MineDojo environment wrapper works with Java 8.
"""

import os
import sys
import traceback

# Set Java 8 before importing MineDojo
os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-8-openjdk-amd64/jre'
os.environ['PATH'] = f"/usr/lib/jvm/java-8-openjdk-amd64/jre/bin:{os.environ.get('PATH', '')}"


def test_java_version():
    """Verify we're using Java 8."""
    print("=" * 60)
    print("Java Version Check")
    print("=" * 60)

    import subprocess
    result = subprocess.run(['java', '-version'], capture_output=True, text=True)
    print(result.stderr)

    if '1.8' in result.stderr or 'version "8' in result.stderr:
        print("✓ Using Java 8")
        return True
    else:
        print("✗ Not using Java 8")
        return False


def test_environment_creation():
    """Test that we can create the MineDojo environment."""
    print("\n" + "=" * 60)
    print("TEST 1: Environment Creation")
    print("=" * 60)

    try:
        from steve1.utils.minedojo_wrapper import make_minedojo_env
        from steve1.VPT.agent import ENV_KWARGS

        print("Creating MineDojo environment with ENV_KWARGS:")
        for key, value in ENV_KWARGS.items():
            print(f"  {key}: {value}")

        env = make_minedojo_env(**ENV_KWARGS)
        print("✓ Environment created successfully")

        # Check action space
        print(f"\nAction space keys: {list(env.action_space.spaces.keys())[:5]}... ({len(env.action_space.spaces)} total)")
        print(f"Observation space keys: {list(env.observation_space.spaces.keys())}")

        return env

    except Exception as e:
        print(f"✗ Failed to create environment: {e}")
        traceback.print_exc()
        return None


def test_environment_reset(env):
    """Test that we can reset the environment."""
    print("\n" + "=" * 60)
    print("TEST 2: Environment Reset (may take 1-2 minutes)")
    print("=" * 60)

    try:
        print("Calling env.reset()...")
        print("(This will compile Minecraft on first run - please wait...)")
        obs = env.reset()
        print(f"✓ Environment reset successfully")
        print(f"Observation type: {type(obs)}")
        print(f"Observation keys: {list(obs.keys()) if isinstance(obs, dict) else 'not a dict'}")

        if isinstance(obs, dict) and 'pov' in obs:
            pov = obs['pov']
            print(f"POV shape: {pov.shape}")
            print(f"POV dtype: {pov.dtype}")
            print(f"POV range: [{pov.min()}, {pov.max()}]")

        return True

    except Exception as e:
        print(f"✗ Failed to reset environment: {e}")
        traceback.print_exc()
        return False


def test_environment_step(env):
    """Test that we can step the environment."""
    print("\n" + "=" * 60)
    print("TEST 3: Environment Step")
    print("=" * 60)

    try:
        # Create a simple action (move forward)
        action = env.action_space.sample()
        # Override with specific action - move forward
        for key in action.keys():
            if key == 'forward':
                action[key] = 1
            elif key == 'camera':
                action[key] = [0.0, 0.0]
            else:
                action[key] = 0

        print("Executing action: forward=1")
        obs, reward, done, info = env.step(action)

        print(f"✓ Environment step successful")
        print(f"Reward: {reward}")
        print(f"Done: {done}")

        if isinstance(obs, dict) and 'pov' in obs:
            pov = obs['pov']
            print(f"Observation POV shape: {pov.shape}")

        return True

    except Exception as e:
        print(f"✗ Failed to step environment: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("STEVE-1 MineDojo Environment Test (Java 8)")
    print("=" * 60 + "\n")

    results = []

    # Check Java version
    java8_ok = test_java_version()
    results.append(("Java 8", java8_ok))

    if not java8_ok:
        print("\n✗ Java 8 not available - cannot continue")
        sys.exit(1)

    # Test 1: Create environment
    env = test_environment_creation()
    results.append(("Environment Creation", env is not None))

    if env is None:
        print("\n✗ Cannot continue tests - environment creation failed")
        sys.exit(1)

    # Test 2: Reset environment
    reset_ok = test_environment_reset(env)
    results.append(("Environment Reset", reset_ok))

    if not reset_ok:
        print("\n✗ Cannot continue tests - environment reset failed")
        env.close()
        sys.exit(1)

    # Test 3: Step environment
    step_ok = test_environment_step(env)
    results.append(("Environment Step", step_ok))

    # Clean up
    print("\nClosing environment...")
    env.close()
    print("✓ Environment closed")

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")

    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)

    print(f"\nPassed: {passed_count}/{total_count}")

    if passed_count == total_count:
        print("\n✓ All tests passed!")
        sys.exit(0)
    else:
        print(f"\n✗ {total_count - passed_count} test(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
