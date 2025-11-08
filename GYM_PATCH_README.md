# Gym 0.19.0 Patch

## The Problem

OpenAI gym 0.19.0 has a bug in its `setup.py` that causes installation to fail on modern Python packaging tools (pip 24+, setuptools 65+):

```python
# Line 12 in gym 0.19.0 setup.py
"atari": ["atari-py==0.2.6", "opencv-python>=3."],
```

The version specifier `>=3.` is invalid - it's missing the minor version number. Modern pip/setuptools reject this as invalid metadata.

## The Fix

Change line 12 to:

```python
"atari": ["atari-py==0.2.6", "opencv-python>=3.0.0"],
```

## Patched Wheel

A pre-built patched wheel is available at:

```
/home/neo/gym-patch/dist/gym-0.19.0-py3-none-any.whl
```

## Installation

```bash
pip install /home/neo/gym-patch/dist/gym-0.19.0-py3-none-any.whl
```

## Building from Source

If you need to rebuild the patched wheel:

```bash
# Clone gym
git clone https://github.com/openai/gym.git gym-patch
cd gym-patch
git checkout 0.19.0

# Apply patch
sed -i "s/'opencv-python>=3.'/'opencv-python>=3.0.0'/" setup.py

# Build wheel
pip install wheel build
python -m build --wheel

# Wheel will be in dist/gym-0.19.0-py3-none-any.whl
```

## Why This Matters

Many reinforcement learning projects (VPT, STEVE-1, etc.) require gym 0.19.0 specifically. Without this patch, these projects cannot be installed on modern Python environments.

## Compatibility

- **Python:** 3.6, 3.7, 3.8, 3.9, 3.10
- **Platform:** Linux, macOS, Windows
- **Dependencies:** numpy>=1.18.0, cloudpickle>=1.2.0,<1.7.0

## Technical Details

The bug exists because pip's version parsing became stricter in version 21.0+ (released 2021). The specifier `>=3.` was technically always invalid per PEP 440, but older pip versions accepted it.

**PEP 440 (Python Package Versioning):** Version numbers must be in the format `N(.N)*` where N is an integer. The specifier `>=3.` ends with a dot, making it invalid.

## Alternative Solutions

1. **Downgrade pip:** `pip install 'pip<21.0'` (not recommended)
2. **Use Docker:** Build environment with older toolchain (complex)
3. **Use this patch:** Simple, direct, reproducible (recommended)

## Credits

- **Original gym:** OpenAI
- **Patch created by:** Claude (AI DevOps Engineer)
- **Date:** November 7, 2025

## License

Gym is licensed under the MIT License. This patch maintains the same license.
