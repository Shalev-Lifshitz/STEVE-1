# Observation Format Debug Findings

## Current Situation

The agent is failing with:
```
RuntimeError: expected input[2, 128, 3, 128] to have 3 channels, but got 128 channels instead
```

## Investigation Results

### 1. Our Code is Correct (Verified)

DEBUG output shows our `_env_obs_to_agent` produces correct shapes:
```
DEBUG: After resize_image: (128, 128, 3)  # HWC format ✓
DEBUG: After transpose: (3, 128, 128)      # CHW format ✓
DEBUG: After batch dim: (1, 3, 128, 128)   # NCHW format ✓
DEBUG: Final img tensor shape: torch.Size([1, 3, 128, 128]) ✓
```

### 2. Error Occurs AFTER Our Code

The error shape `[2, 128, 3, 128]` appears AFTER:
- Our method returns `[1, 3, 128, 128]`
- CFG duplication creates `[2, 3, 128, 128]`
- But then something transforms it to `[2, 128, 3, 128]`

### 3. Processing Pipeline

**steve1/embed_conditioned_policy.py:act()** (line 324-339):
```python
# Our method returns: [1, 3, 128, 128]

if cond_scale is not None:
    # Line 330: CFG duplication
    obs = tree_map(lambda x: th.cat([x, x], dim=0), obs)
    # Now obs["img"] = [2, 3, 128, 128] ✓

# Line 336: Add time dimension
obs = tree_map(lambda x: x.unsqueeze(1), obs)
# Now obs["img"] = [2, 1, 3, 128, 128] (5D tensor)

# Line 339: Call forward
(pd, vpred, _), state_out = self(obs=obs, first=first, state_in=state_in)
```

**steve1/embed_conditioned_policy.py:forward()** (line 200-205):
```python
def forward(self, ob, state_in, context):
    b, t = ob["img"].shape[:2]  # Extract batch=2, time=1

    x = self.img_preprocess(ob["img"])  # Normalize, shape unchanged
    x = self.img_process(x)  # THIS is where error happens
```

### 4. The Problem

The observation format is changing BETWEEN lines 204-205:
- Line 204: Should receive `[2, 1, 3, 128, 128]`
- Line 205: Error shows `[2, 128, 3, 128]` (wrong!)

This suggests `img_preprocess` or something before `img_process` is reshaping the tensor incorrectly.

### 5. ImgPreprocessing Analysis

**steve1/VPT/lib/policy.py:39-45**:
```python
def forward(self, img):
    x = img.to(dtype=th.float32)
    if self.img_mean is not None:
        x = (x - self.img_mean) / self.img_std
    else:
        x = x / self.ob_scale
    return x
```

This should NOT change shape - it only normalizes values.

### 6. Hypothesis

There may be a reshape/view operation somewhere that's causing the issue. The error shape `[2, 128, 3, 128]` suggests dimensions are being permuted or reshaped incorrectly somewhere between `img_preprocess` and the CNN forward pass.

## Next Steps

1. Add debug output to `img_preprocess.forward()` to see actual shape
2. Add debug output before `img_process` call to verify shape
3. Check if there's any reshape operation in the policy network initialization
4. Verify the img_mean/img_std parameters if they exist

## Key Question

**Why does the shape become `[2, 128, 3, 128]` instead of staying `[2, 3, 128, 128]`?**

The dimensions appear to be:
- Expected: (batch*time, channels, height, width) = (2, 3, 128, 128)
- Actual: (batch*time, height, channels, width) = (2, 128, 3, 128)

This looks like HWC format is being used instead of CHW somewhere in the processing pipeline AFTER our code.
