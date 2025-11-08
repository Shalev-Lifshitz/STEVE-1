# STEVE-1 Installation Status

**Date:** November 7, 2025  
**Status:** ⚠️ **BLOCKED** - Cannot install due to legacy dependency issues

---

## Problem Summary

STEVE-1 requires gym 0.19, which has a bug in its `setup.py` that makes it incompatible with modern Python packaging tools.

**The Bug:**
```python
# In gym 0.19's setup.py:
'opencv-python>=3.'  # ❌ Invalid - missing minor version
```

This causes installation to fail on all modern pip/setuptools versions.

---

## What We Tried

1. ✅ **Conda environment created** (steve1, Python 3.10)
2. ✅ **PyTorch installed** (2.0 with CUDA 11.7)
3. ❌ **Downgraded setuptools** (to 65.5.0) - still failed
4. ❌ **Downgraded pip** (to 24.0) - still failed
5. ❌ **Attempted gym 0.19 install** - invalid metadata

---

## Why This Is Hard

**STEVE-1 has conflicting legacy dependencies:**

```
VPT → requires gym==0.19 (broken in 2024+)
MineRL → requires Java 8 + Gradle build (we have Java 21)
MineDojo → requires gym==0.21 (also broken)
MineCLIP → depends on MineDojo
```

All paths are blocked.

---

## Solutions

### Option 1: Fix gym 0.19 Locally ⭐ RECOMMENDED

**Create a patched wheel:**

```bash
# Clone gym
git clone https://github.com/openai/gym
cd gym
git checkout 0.19.0

# Edit setup.py
sed -i "s/'opencv-python>=3.'/'opencv-python>=3.0.0'/" setup.py

# Build wheel
pip install wheel
python setup.py bdist_wheel

# Install the fixed wheel
pip install dist/gym-0.19.0-py3-none-any.whl
```

**Time:** 30 minutes  
**Success Rate:** High  
**Risk:** Low

---

### Option 2: Use Docker Container

**Find or create a Docker image with working environment:**

```dockerfile
FROM python:3.8
# Use older Python + pip versions that work with gym 0.19
RUN pip install gym==0.19 --no-deps
...
```

**Time:** 1-2 hours  
**Success Rate:** Very High  
**Risk:** Low  
**Downside:** Isolated environment

---

### Option 3: Use Alternative (Voyager or MineDojo Agent)

**Voyager** - More modern Minecraft agent:
- Uses GPT-4 for planning
- More actively maintained
- Better documentation
- No gym 0.19 dependency

**MineDojo GROOT** - Generalist agent:
- Similar capabilities
- More modern codebase
- Better maintained

**Time:** 1 hour to evaluate + setup  
**Success Rate:** High  
**Benefit:** Avoid legacy dependency hell

---

### Option 4: Wait for STEVE-1 v2 or Community Fix

Check if:
- STEVE-1 has been updated
- Community has created working forks
- Modern alternatives exist

---

## My Recommendation

**For immediate progress:** Try **Option 1** (patch gym locally)

**For production use:** Consider **Option 3** (modern alternatives)

**For research replication:** Use **Option 2** (Docker with exact environment)

---

## Files Created

- `/home/neo/STEVE-1/` - Repository (cloned)
- `/home/neo/STEVE-1/install_steve1.sh` - Installation script (blocked)
- Conda environment: `steve1` (partially configured)

## To Continue

If you want to proceed with Option 1 (patching gym), I can:
1. Clone and patch gym 0.19
2. Build a working wheel
3. Continue with STEVE-1 installation

**Estimated time to working STEVE-1:** 1-2 hours (with Option 1)

---

*Status as of: November 7, 2025, 19:20 UTC*  
*Prepared by: Claude (AI Assistant)*
