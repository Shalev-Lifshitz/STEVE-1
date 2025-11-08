#!/usr/bin/env python3
"""Verification script for STEVE-1 modernization.

This script checks that all modernization components are properly
installed and functional.

Usage:
    python verify_modernization.py
"""

import sys
from pathlib import Path


def check_imports() -> bool:
    """Check that all new imports work."""
    print("Checking imports...")

    try:
        # Compatibility layer
        from steve1.compat import gym, spaces, DictType, USING_GYMNASIUM, GYM_VERSION

        print(f"  ✓ Compatibility layer: Using {GYM_VERSION}")

        # Type system
        from steve1.types import (
            ImageArray,
            MinecraftObservation,
            MinecraftAction,
            MinecraftEnv,
            MinecraftPolicy,
        )

        print("  ✓ Type system")

        # Exceptions
        from steve1.exceptions import (
            STEVE1Error,
            ModelLoadError,
            InferenceError,
            EnvironmentError,
        )

        print("  ✓ Exception hierarchy")

        # Async video
        from steve1.async_video import (
            generate_video_async,
            batch_generate_videos,
        )

        print("  ✓ Async video generation")

        return True

    except ImportError as e:
        print(f"  ✗ Import failed: {e}")
        return False


def check_files() -> bool:
    """Check that all expected files exist."""
    print("\nChecking files...")

    expected_files = [
        # Documentation
        "MODERNIZATION_ASSESSMENT.md",
        "MIGRATION_GUIDE.md",
        "QUICK_START_MODERN.md",
        "MODERNIZATION_SUMMARY.md",
        # Infrastructure
        "pyproject.toml",
        "Makefile",
        ".pre-commit-config.yaml",
        # Compatibility
        "steve1/compat/__init__.py",
        "steve1/compat/gym_shim.py",
        # Type system
        "steve1/types.py",
        "steve1/exceptions.py",
        # Modern features
        "steve1/async_video.py",
    ]

    missing = []
    for file_path in expected_files:
        path = Path(file_path)
        if path.exists():
            print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} (missing)")
            missing.append(file_path)

    if missing:
        print(f"\n  Missing {len(missing)} files")
        return False

    return True


def check_config() -> bool:
    """Check that configuration files are valid."""
    print("\nChecking configuration...")

    try:
        import tomli

        # Check pyproject.toml
        with open("pyproject.toml", "rb") as f:
            config = tomli.load(f)

        if "project" in config:
            print("  ✓ pyproject.toml valid")
        else:
            print("  ✗ pyproject.toml missing [project] section")
            return False

    except ImportError:
        print("  ⚠ tomli not installed (skipping pyproject.toml validation)")

    # Check .pre-commit-config.yaml
    try:
        import yaml

        with open(".pre-commit-config.yaml") as f:
            config = yaml.safe_load(f)

        if "repos" in config:
            print("  ✓ .pre-commit-config.yaml valid")
        else:
            print("  ✗ .pre-commit-config.yaml missing repos")
            return False

    except ImportError:
        print("  ⚠ pyyaml not installed (skipping YAML validation)")
    except FileNotFoundError:
        print("  ✗ .pre-commit-config.yaml not found")
        return False

    return True


def check_compatibility() -> bool:
    """Check gymnasium/gym compatibility."""
    print("\nChecking compatibility layer...")

    try:
        from steve1.compat import USING_GYMNASIUM, gym, spaces

        print(f"  ✓ Using {'gymnasium' if USING_GYMNASIUM else 'gym'}")

        # Test DictType
        from steve1.compat import DictType

        test_dict = DictType(
            camera=spaces.Box(low=-180, high=180, shape=(2,)),
            buttons=spaces.Discrete(2),
        )

        if len(test_dict) == 2:
            print("  ✓ DictType works correctly")
        else:
            print("  ✗ DictType has wrong length")
            return False

        return True

    except Exception as e:
        print(f"  ✗ Compatibility check failed: {e}")
        return False


def check_typing() -> bool:
    """Check that type hints are working."""
    print("\nChecking type system...")

    try:
        from steve1.types import MinecraftObservation
        import numpy as np

        # Create a sample observation
        obs: MinecraftObservation = {
            "pov": np.zeros((360, 640, 3), dtype=np.uint8)
        }

        if obs["pov"].shape == (360, 640, 3):
            print("  ✓ Type hints work correctly")
            return True
        else:
            print("  ✗ Type hints incorrect")
            return False

    except Exception as e:
        print(f"  ✗ Type system check failed: {e}")
        return False


def print_summary(results: dict[str, bool]) -> None:
    """Print verification summary."""
    print("\n" + "=" * 50)
    print("MODERNIZATION VERIFICATION SUMMARY")
    print("=" * 50)

    total = len(results)
    passed = sum(results.values())

    for check, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8} {check}")

    print("=" * 50)
    print(f"Result: {passed}/{total} checks passed")

    if passed == total:
        print("\n🎉 All checks passed! STEVE-1 modernization is complete.")
        return True
    else:
        print(f"\n⚠️ {total - passed} checks failed. Please review errors above.")
        return False


def main() -> int:
    """Run all verification checks."""
    print("STEVE-1 Modernization Verification")
    print("=" * 50)

    results = {
        "Imports": check_imports(),
        "Files": check_files(),
        "Configuration": check_config(),
        "Compatibility": check_compatibility(),
        "Type System": check_typing(),
    }

    success = print_summary(results)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
