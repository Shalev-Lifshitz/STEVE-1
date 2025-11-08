#!/usr/bin/env python
"""
Basic MineStudio Integration Test

This script tests that MineStudio is properly installed and can be imported.
Run this FIRST to verify installation before running full integration tests.
"""

import sys


def test_minestudio_import():
    """Test that MineStudio can be imported."""
    print("=" * 60)
    print("MineStudio Basic Import Test")
    print("=" * 60)
    print()

    try:
        import minestudio
        print("✓ MineStudio imported successfully")
        try:
            version = minestudio.__version__
            print(f"✓ MineStudio version: {version}")
        except:
            print("  (Version information not available)")
        return True
    except ImportError as e:
        print(f"✗ Failed to import MineStudio: {e}")
        print()
        print("To install MineStudio, run:")
        print("  bash install_minestudio.sh")
        print("Or manually:")
        print("  conda activate steve1")
        print("  pip install minestudio")
        return False


def test_simulator_import():
    """Test that MinecraftSim can be imported."""
    print()
    print("Testing MinecraftSim import...")

    try:
        from minestudio.simulator import MinecraftSim
        print("✓ MinecraftSim imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Failed to import MinecraftSim: {e}")
        return False


def test_wrapper_import():
    """Test that our wrapper can be imported."""
    print()
    print("Testing MineStudio wrapper import...")

    try:
        from steve1.utils.minestudio_wrapper import MineStudioToMineRLWrapper, make_minestudio_env
        print("✓ MineStudio wrapper imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Failed to import wrapper: {e}")
        return False


def test_dependencies():
    """Test required dependencies."""
    print()
    print("Testing dependencies...")

    dependencies = {
        'numpy': 'numpy',
        'gym': 'gym/gymnasium',
    }

    all_ok = True
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"✓ {name} available")
        except ImportError:
            print(f"✗ {name} missing")
            all_ok = False

    return all_ok


def main():
    """Run all basic tests."""
    print()
    results = []

    results.append(("MineStudio import", test_minestudio_import()))
    results.append(("MinecraftSim import", test_simulator_import()))
    results.append(("Wrapper import", test_wrapper_import()))
    results.append(("Dependencies", test_dependencies()))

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
        print("All basic tests passed! ✓")
        print()
        print("Next steps:")
        print("1. Run integration test: python test_minestudio_integration.py")
        print("2. Run performance benchmark: python benchmark_minestudio.py")
        print("3. Run demo: python demo_walk_forward.py")
        return 0
    else:
        print()
        print("Some tests failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
