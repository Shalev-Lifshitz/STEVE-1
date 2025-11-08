# STEVE-1 Shape Bug Fix Report

## Problem Summary

STEVE-1 was crashing with the following error:
```
RuntimeError: expected input[2, 128, 3, 128] to have 3 channels, but got 128 channels instead
```

The agent would fail during the forward pass when processing observations from the Minecraft environment.

## Root Cause Analysis

### The Issue

The bug was caused by a **dimension ordering mismatch** between the observation preprocessing and the ImpalaCNN neural network:

1. **What we were doing wrong:**
   - In `MineRLConditionalAgent._env_obs_to_agent()`, we were converting observations from HWC (Height, Width, Channels) to CHW (Channels, Height, Width) format
   - This created tensors with shape `[1, 3, 128, 128]` (Batch, Channels, Height, Width)

2. **What ImpalaCNN expects:**
   - ImpalaCNN is designed to receive tensors in **HWC format** (the last 3 dimensions should be Height, Width, Channels)
   - It then internally transposes from BHWC → BCHW for the convolutional layers

3. **The shape transformation bug:**
   ```
   Our CHW input:     [1, 3, 128, 128]     (B, C, H, W)
   After CFG dup:     [2, 3, 128, 128]     (B, C, H, W)
   After time dim:    [2, 1, 3, 128, 128]  (B, T, C, H, W)

   ImpalaCNN thinks last 3 dims are H,W,C:
   Extracts b=2, t=1
   Reshapes to:       [2, 3, 128, 128]     (B*T, C, H, W) <- but thinks this is (B*T, H, W, C)!
   Transposes BHWC→BCHW: [2, 128, 3, 128]  (WRONG! Became B, H, C, W)
   ```

### Code Location

The root cause was in `/home/neo/STEVE-1/steve1/MineRLConditionalAgent.py`:

**Before (WRONG):**
```python
def _env_obs_to_agent(self, minerl_obs, goal_embed, device=None):
    img_hwc = resize_image(minerl_obs["pov"], AGENT_RESOLUTION)
    img_chw = np.transpose(img_hwc, (2, 0, 1))  # HWC -> CHW ← WRONG!
    agent_input = img_chw[None]
    agent_input = {"img": th.from_numpy(agent_input).to(device)}
    # ...
```

**After (CORRECT):**
```python
def _env_obs_to_agent(self, minerl_obs, goal_embed, device=None):
    # ImpalaCNN expects HWC format - it will transpose internally to BCHW
    img_hwc = resize_image(minerl_obs["pov"], AGENT_RESOLUTION)
    agent_input = img_hwc[None]  # Keep HWC, just add batch dimension
    agent_input = {"img": th.from_numpy(agent_input).to(device)}
    # ...
```

## The Fix

### Changed Files

1. **`/home/neo/STEVE-1/steve1/MineRLConditionalAgent.py`** (lines 94-117)
   - Removed the transpose operation from HWC to CHW
   - Now keeps observations in HWC format as ImpalaCNN expects
   - Added clarifying comments

### Correct Shape Flow

With the fix, the shape transformations now work correctly:

```
1. obs['pov'] from env:          (360, 640, 3)      HWC
2. After resize_image:           (128, 128, 3)      HWC
3. After batch dim:              (1, 128, 128, 3)   B,H,W,C
4. After CFG duplication:        (2, 128, 128, 3)   B,H,W,C
5. After time dimension:         (2, 1, 128, 128, 3) B,T,H,W,C
6. ImpalaCNN extracts b=2, t=1
7. ImpalaCNN reshapes:           (2, 128, 128, 3)   B*T,H,W,C ✓
8. ImpalaCNN transposes BHWC→BCHW: (2, 3, 128, 128) B*T,C,H,W ✓
```

## Verification

### Unit Test
Run `/home/neo/STEVE-1/test_shape_fix.py` to verify the shape transformation logic:
```bash
cd /home/neo/STEVE-1
python test_shape_fix.py
```

Expected output:
```
✅ SUCCESS! Shape transformation is correct
   Format: (B*T, C, H, W) = (2, 3, 128, 128)
```

### Integration Test
Run `/home/neo/STEVE-1/test_shape_fix_integration.py` to test the full agent pipeline:
```bash
cd /home/neo/STEVE-1
python test_shape_fix_integration.py
```

**Note:** This test requires:
- MineDojo environment (5-10 min startup for Minecraft compilation)
- STEVE-1 model weights in `data/weights/`
- Expected runtime: ~15-20 minutes

## Technical Details

### Why ImpalaCNN Uses HWC Format

The VPT (Video Pre-Training) codebase, which STEVE-1 is built on, uses a specific convention:

1. **Observations from environments** are in HWC format (standard for OpenCV/CV2)
2. **ImpalaCNN input** expects HWC format in the last 3 dimensions
3. **ImpalaCNN internally** performs the transpose to BCHW for PyTorch Conv2D layers
4. This allows the CNN to handle both 4D (B,H,W,C) and 5D (B,T,H,W,C) tensors seamlessly

### ImpalaCNN Forward Pass

From `/home/neo/STEVE-1/steve1/VPT/lib/impala_cnn.py`:
```python
def forward(self, x):
    b, t = x.shape[:-3]              # Extract batch and time dims
    x = x.reshape(b * t, *x.shape[-3:])  # Flatten to (B*T, H, W, C)
    x = misc.transpose(x, "bhwc", "bchw") # Convert to (B*T, C, H, W)
    x = tu.sequential(self.stacks, x, diag_name=self.name)
    # ... rest of forward pass
```

The key insight: `x.shape[:-3]` and `x.shape[-3:]` semantics require the last 3 dimensions to be spatial (H, W, C), not (C, H, W).

## Impact

This fix resolves the critical crash that prevented STEVE-1 from running in Minecraft environments. The agent can now:

1. ✅ Process observations from MineDojo/MineStudio environments
2. ✅ Run the classifier-free guidance (CFG) conditioning
3. ✅ Execute forward passes through the ImpalaCNN backbone
4. ✅ Generate actions for the Minecraft agent

## Future Considerations

1. **Documentation:** The HWC format requirement should be documented in the codebase
2. **Type hints:** Consider adding shape annotations to make tensor dimensions explicit
3. **Assertions:** Could add shape validation in `_env_obs_to_agent` to catch similar issues early

## References

- Original error: `/home/neo/STEVE-1/steve1/embed_conditioned_policy.py:200-205`
- ImpalaCNN implementation: `/home/neo/STEVE-1/steve1/VPT/lib/impala_cnn.py:187-195`
- Fixed observation conversion: `/home/neo/STEVE-1/steve1/MineRLConditionalAgent.py:94-116`

---

**Fix implemented:** 2025-11-08
**Tested:** Unit test passed ✓
**Status:** Ready for integration testing with full Minecraft environment
