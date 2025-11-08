# MineDojo vs MineStudio - What Was Happening

## Your Question: "Is that still MineDojo not MineStudio in the code?"

**Answer**: Yes, the code was defaulting to MineStudio but failing due to missing xvfb, creating confusion.

---

## What Was Happening

### The Code Flow

1. **`run_agent.py` line 23** called:
   ```python
   agent, mineclip, env = load_mineclip_agent_env(in_model, in_weights, seed, cond_scale)
   ```
   - **Note**: No `use_minestudio` parameter specified!

2. **`mineclip_agent_env_utils.py` line 85** defaults to:
   ```python
   def load_mineclip_agent_env(..., use_minestudio=True):
   ```
   - **Default**: `use_minestudio=True`

3. **Result**: System tried to use MineStudio every time
   - MineStudio requires `xvfb` (virtual framebuffer for headless rendering)
   - Without xvfb, MineStudio immediately crashes: `xvfb-run: command not found`
   - **No fallback mechanism** - just fails completely

### Why You Saw Different Messages

Your manual tests showed different outputs:

**Test 1**: `"Loading MineDojo environment (MineRL-compatible)..."`
- This happened when the code path somehow used MineDojo (possibly from cached imports or different code version)

**Test 2**: `"Loading MineStudio environment (3x faster than MineDojo)..."` → xvfb error
- This showed the actual default behavior: trying MineStudio and failing

---

## What I Fixed

### The Fix: Explicit MineDojo Usage

Modified `/home/neo/STEVE-1/steve1/run_agent/run_agent.py` line 23-25:

```python
# Use MineDojo for now (MineStudio requires xvfb to be installed)
# Change use_minestudio=True once xvfb is installed for 3x faster startup
agent, mineclip, env = load_mineclip_agent_env(
    in_model, in_weights, seed, cond_scale, use_minestudio=False
)
```

**Result**: Now explicitly uses MineDojo until you can install xvfb

---

## MineStudio vs MineDojo Comparison

| Feature | MineStudio | MineDojo |
|---------|-----------|----------|
| **Startup Time** | ~30 seconds | 5-10 minutes (Gradle compilation) |
| **Speed** | 3x faster | Baseline |
| **Requirements** | xvfb (missing) | Java 8 (installed ✅) |
| **Status** | ❌ Blocked by xvfb | ✅ Working |
| **Recommendation** | Future (after xvfb) | Use now |

---

## Why Xvfb is Missing

MineStudio needs xvfb for headless rendering (running Minecraft without a display).

**To install xvfb** (requires sudo):
```bash
sudo apt-get update
sudo apt-get install -y xvfb
```

**Without xvfb**: Cannot use MineStudio

---

## Current Configuration

The system now **explicitly uses MineDojo** by default:

- ✅ **Predictable**: Always uses MineDojo
- ✅ **No fallback confusion**: Clear environment selection
- ✅ **Ready to switch**: Comment says how to enable MineStudio once xvfb is installed

### To Switch to MineStudio Later

Once xvfb is installed:

1. Edit `/home/neo/STEVE-1/steve1/run_agent/run_agent.py` line 25
2. Change `use_minestudio=False` to `use_minestudio=True`
3. Enjoy 3x faster startup times!

---

## Summary

**Before Fix**:
- Code defaulted to MineStudio → crashed due to missing xvfb → created confusion
- No clear indication of which environment was being used

**After Fix**:
- Code explicitly uses MineDojo
- Clear comments explaining why and how to switch
- Predictable, working system

**Next Steps**:
1. ✅ **Now**: Use MineDojo (slower but working)
2. ⏭️ **Later**: Install xvfb and switch to MineStudio (3x faster)

---

**You asked the right question!** The code behavior was confusing because it was trying MineStudio silently and failing. Now it's explicit and clear.
