# Observation Format Debugging Summary

## 🔍 The Core Issue

**Error**: `RuntimeError: expected input[2, 128, 3, 128] to have 3 channels, but got 128 channels instead`

**What this means**: The observation tensor has shape (N, H, C, W) = (2, 128, 3, 128) but PyTorch CNNs expect (N, C, H, W) = (2, 3, 128, 128).

---

## 📝 Investigation Timeline

### 1. Initial Approach: Added Transpose to Fix Format

**What I did**:
- Modified `steve1/MineRLConditionalAgent.py` to add HWC → CHW transpose
- Modified `steve1/utils/minedojo_wrapper.py` to add CHW → HWC transpose
- Reason: Assumed cv2.resize needs HWC and PyTorch needs CHW

**Result**: Same error persisted despite code looking correct

### 2. Created Debug Script

**File**: `/home/neo/STEVE-1/debug_observation_shapes.py`

**Results**: ✅ **SUCCESS!**
- Wrapper returns HWC: `(640, 360, 3)` ✓
- Resize maintains HWC: `(128, 128, 3)` ✓
- Transpose to CHW: `(3, 128, 128)` ✓
- Batch dimension: `(1, 3, 128, 128)` ✓
- CFG format: `(2, 3, 128, 128)` ✓

**Conclusion**: The observation format pipeline works perfectly IN ISOLATION

### 3. Checked Original Code

**Discovery**: The original STEVE-1 code does **NOT** have any transpose!

**Original `_env_obs_to_agent` method**:
```python
agent_input = resize_image(minerl_obs["pov"], AGENT_RESOLUTION)[None]
agent_input = {"img": th.from_numpy(agent_input).to(device)}
```

**No transpose**: It uses `resize_image` result directly, which returns HWC from `cv2.resize`.

---

## 🤔 The Paradox

The original code has these facts:
1. `cv2.resize` returns HWC format
2. Original code adds batch dimension → (1, H, W, C)
3. Converts to PyTorch tensor → still (1, H, W, C)
4. PyTorch CNNs expect (N, C, H, W)

**This suggests the original code should fail with the same error!**

Unless:
- The environment provides data in a different format than expected
- There's preprocessing somewhere that does the transpose
- The original system used a different environment wrapper

---

## 🔧 Current Status

### Code State
- ✅ **Reverted `MineRLConditionalAgent.py`** to original (no transpose)
- ✅ **Python cache cleared**
- ❓ Testing original code behavior (test timed out at MineDojo loading)

### What We Know
1. Our modified code with transpose: **Passes debug script but fails in agent**
2. Original code without transpose: **Should theoretically fail but might work**
3. MineDojo wrapper: **Returns HWC as expected by cv2.resize**

---

## 🎯 Next Steps to Resolve

### Option 1: Find Missing Preprocessing
- Search for any preprocessing that might transpose the data
- Check if `ImgPreprocessing` or another component handles format conversion

### Option 2: Check Environment Compatibility
- The original STEVE-1 might have used MineRL native environment (not MineDojo)
- Our MineDojo wrapper might return data in different format than expected
- Need to verify what format the original system expected

### Option 3: Complete System Test
- Let original code run fully (give it 10+ min for MineDojo to load)
- See if it completes successfully or fails with error
- This will tell us if the original code works or was already broken

---

## 📊 Key Files

1. **`steve1/MineRLConditionalAgent.py:94-109`** - Observation conversion method
2. **`steve1/utils/minedojo_wrapper.py:178-204`** - Format conversion in wrapper
3. **`steve1/VPT/agent.py:100-105`** - `resize_image` function
4. **`steve1/embed_conditioned_policy.py:200-210`** - Forward pass with CFG
5. **`debug_observation_shapes.py`** - Verification script (passes ✓)

---

## 💡 Hypothesis

The most likely explanation:
1. **Original code expects CHW from environment** (not HWC)
2. **Original environment** (likely MineRL native, not MineDojo) provided CHW
3. **Our MineDojo wrapper** provides HWC (standard cv2 format)
4. **Solution**: Don't transpose in wrapper, keep CHW as-is OR transpose in `_env_obs_to_agent`

---

## ⚠️ Current Blocker

Cannot determine true format without:
1. Running original code to completion (requires 10+ min MineDojo load)
2. OR finding documentation on original environment format
3. OR testing with MineRL native environment instead of MineDojo

---

**Status**: 🔴 **Blocked - Investigating observation format mismatch**

**Last Updated**: 2025-11-07 (continued session debugging)
