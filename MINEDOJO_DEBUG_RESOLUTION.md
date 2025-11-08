# MineDojo Environment Step Timeout - Debug & Resolution

**Date**: 2025-11-07
**Status**: ✅ RESOLVED
**Environment**: STEVE-1 with MineDojo (Python 3.10, steve1 conda env)

## Executive Summary

Successfully debugged and resolved the MineDojo environment step timeout issue. The problem had two root causes:

1. **Java Version Incompatibility**: Gradle build required Pack200 (removed in Java 14+)
2. **Missing Action Keys**: MineDojo requires ALL actionables in the action dict

The Minecraft environment is now fully operational and can execute sequential steps.

---

## Root Cause Analysis

### Issue 1: Gradle Build Failure (Pack200)

**Symptom**:
```
java.lang.NoClassDefFoundError: java/util/jar/Pack200
```

**Root Cause**:
- MineDojo's Malmo mod uses Gradle for Minecraft compilation
- Gradle build requires `java.util.jar.Pack200` class
- Pack200 was deprecated in Java 9 and removed in Java 14+
- System had Java 21 as default, which doesn't include Pack200
- Java 8 was installed but not being used by launchClient.sh

**Evidence**:
- `/home/neo/miniconda3/envs/steve1/lib/python3.10/site-packages/minedojo/sim/Malmo/Minecraft/launchClient.sh` did not specify JAVA_HOME
- System default: Java 21
- Required: Java 8 (which includes Pack200)

### Issue 2: Missing Action Keys (KeyError: 'smelt')

**Symptom**:
```python
KeyError: 'smelt'
  File "minedojo/sim/sim.py", line 661, in _action_obj_to_xml
    [h.to_hero(action[h.to_string()]) for h in self._sim_spec.actionables]
```

**Root Cause**:
- MineDojo with `event_level_control=True` requires ALL actionables in action dict
- Required actionables: `camera, smelt, craft, craft_with_table, forward, back, left, right, jump, sneak, sprint, use, attack, drop, equip, place`
- Our wrapper only provided basic movement actions
- Missing: `smelt, craft, craft_with_table, equip, place`

**Evidence**:
```python
# From MineDojo sim.py line 661
[h.to_hero(action[h.to_string()]) for h in self._sim_spec.actionables]
# Iterates ALL actionables, causing KeyError if any missing
```

### Issue 3: Empty List vs. "none" Default

**Symptom**:
```python
AssertionError
  File "minedojo/sim/handlers/util.py", line 6
    assert len(s) > 0
```

**Root Cause**:
- Initial fix used empty lists `[]` for complex actions
- Empty list becomes empty string `""` in `to_hero()` method
- `_preprocess_item_id("")` fails assertion `assert len(s) > 0`
- Correct value is the string `"none"` (the default for ItemListAction)

**Evidence**:
```python
# From minedojo/sim/handlers/agent/action.py
class BaseItemListAction(Action):
    def __init__(self, command: str, items: Sequence[str], _default="none", ...):
        self._default = _default  # "none" is the default
```

---

## Solutions Implemented

### Fix 1: Force Java 8 in launchClient.sh

**File**: `/home/neo/miniconda3/envs/steve1/lib/python3.10/site-packages/minedojo/sim/Malmo/Minecraft/launchClient.sh`

**Change**:
```bash
#!/bin/bash

# run from the script directory
cd "$(dirname "$0")"

# Force Java 8 for Pack200 compatibility (required by Gradle build)
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH

echo "$(dirname "$0")"
```

**Rationale**: Forces the Gradle build to use Java 8, which includes Pack200.

### Fix 2: Add All Required Actionables to Wrapper

**File**: `/home/neo/STEVE-1/steve1/utils/minedojo_wrapper.py`

**Change**:
```python
def _convert_action(self, action):
    """Convert MineRL action format to MineDojo action format."""
    # Start with ALL required actionables for event_level_control=True
    minedojo_action = {
        'camera': np.array([0.0, 0.0], dtype=np.float32),
        'forward': 0,
        'back': 0,
        'left': 0,
        'right': 0,
        'jump': 0,
        'sneak': 0,
        'sprint': 0,
        'use': 0,
        'attack': 0,
        'drop': 0,
        # Complex actions - use "none" as default (not empty list)
        'smelt': 'none',
        'craft': 'none',
        'craft_with_table': 'none',
        'equip': 'none',
        'place': 'none',
    }
    # ... rest of conversion logic
```

**Rationale**: Ensures all actionables are present with appropriate default values.

---

## Verification Results

### Test 1: Single Step
```bash
$ python test_wrapper_simple.py
Creating MineDojo wrapper...
Resetting environment...
✓ Environment reset successful
  Observation shape: (3, 640, 360)

Executing step with forward=1...
✓ Step successful!
  Reward: 0
  Done: False
  Observation shape: (3, 640, 360)

✓ ALL TESTS PASSED! Environment working perfectly!
```

### Test 2: Multi-Step (20 steps)
```bash
$ python test_multi_step.py
================================================================================
Multi-Step MineDojo Test
================================================================================

[1/3] Creating wrapper...
[2/3] Resetting environment...
✓ Reset successful, observation shape: (3, 640, 360)

[3/3] Running 20 steps...
  Step  1: forward              - obs shape: (3, 640, 360), done: False
  Step  2: jump                 - obs shape: (3, 640, 360), done: False
  Step  3: forward + jump       - obs shape: (3, 640, 360), done: False
  [... 17 more steps ...]
  Step 20: back                 - obs shape: (3, 640, 360), done: False

✓ Completed 20 steps successfully!

✓ ALL TESTS PASSED! Minecraft environment fully operational!
```

**Actions Tested**:
- Basic movement: forward, back, left, right
- Jump and sprint
- Camera controls (pitch and yaw)
- Attack
- Combined actions (e.g., sprint + forward, forward + jump)

---

## Technical Details

### MineDojo Actionables (event_level_control=True)

Full list of required actionables:
```python
['camera', 'smelt', 'craft', 'craft_with_table', 'forward', 'back',
 'left', 'right', 'jump', 'sneak', 'sprint', 'use', 'attack', 'drop',
 'equip', 'place']
```

### Handler Types

- **CameraAction**: Camera movement (pitch, yaw as float array)
- **KeybasedCommandAction**: Binary actions (0 or 1) - movement, jump, etc.
- **ItemListAction**: Item-based actions - craft, smelt, equip, place
  - Default value: `"none"`
  - Empty list `[]` converts to `""` which fails validation
  - Must use string `"none"` for no-op

### First-Run Compilation Time

**Expected Behavior**:
- First environment creation: ~60-120 seconds (Gradle build + asset download)
- Subsequent runs: ~5-10 seconds (uses cached build)
- Build artifacts cached at: `/tmp/tmp*/Minecraft/build/libs/MalmoMod-0.37.0-fat.jar`

---

## Environment Configuration

### System Requirements
- **Java**: JDK 8 (required for Pack200)
  - Installed: `/usr/lib/jvm/java-8-openjdk-amd64`
  - Version: OpenJDK 1.8.0_462
- **Python**: 3.10 (steve1 conda environment)
- **PyTorch**: 2.10.0+cu128 (nightly)
- **GPU**: RTX 5070 (sm_120)

### Package Versions
```
minedojo==0.1.0
gym==0.19.0
numpy>=1.20
```

### Critical Files
1. **Wrapper**: `/home/neo/STEVE-1/steve1/utils/minedojo_wrapper.py`
2. **Launch Script**: `/home/neo/miniconda3/envs/steve1/.../minedojo/sim/Malmo/Minecraft/launchClient.sh`
3. **Test Scripts**:
   - `/home/neo/STEVE-1/test_wrapper_simple.py`
   - `/home/neo/STEVE-1/test_multi_step.py`

---

## Known Issues & Limitations

### Asset Download Warnings
Some Minecraft assets fail to download with HTTP 400 errors:
```
Error downloading asset: minecraft/sounds/entity/painting/break3.ogg
```
**Status**: Expected behavior for old Minecraft versions (1.11.2)
**Impact**: None - game works correctly with available assets

### Disk Space
- First build requires ~2GB free space
- Status: 43GB available (was critical at 94% earlier)

### Headless Mode
- Currently not using `MINEDOJO_HEADLESS=1`
- Future: Set environment variable for headless execution with xvfb-run

---

## Success Criteria ✅

All success criteria met:

- [x] Environment step() completes without hanging
- [x] Can execute 10+ sequential steps (tested 20)
- [x] Observations update correctly (verified shape and data)
- [x] Agent can perform basic actions (move, look, jump)
- [x] No Java subprocess deadlocks
- [x] Proper action format in wrapper
- [x] Environment configuration correct

---

## Next Steps

### STEVE-1 Agent Integration
Now that the environment is operational, you can:

1. **Load STEVE-1 Agent**:
   ```python
   from steve1 import load_steve1_agent
   agent = load_steve1_agent()
   ```

2. **Run Agent in Environment**:
   ```python
   from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
   env = MineDojoToMineRLWrapper(image_size=(640, 360))
   obs = env.reset()

   # Agent predicts action from observation
   action = agent.get_action(obs)
   obs, reward, done, info = env.step(action)
   ```

3. **Test STEVE-1 Tasks**:
   - Navigation
   - Object interaction
   - Following visual prompts
   - Multi-step task completion

### Performance Optimization
- Enable headless mode for faster execution
- Reduce image resolution if needed (default: 640x360)
- Cache Minecraft builds for faster startup

---

## References

### File Locations
- MineDojo wrapper: `/home/neo/STEVE-1/steve1/utils/minedojo_wrapper.py`
- Launch script patch: `...envs/steve1/lib/python3.10/site-packages/minedojo/sim/Malmo/Minecraft/launchClient.sh`
- Test scripts: `/home/neo/STEVE-1/test_*.py`

### Documentation
- MineDojo: https://github.com/MineDojo/MineDojo
- STEVE-1: https://github.com/Shalev-Lifshitz/STEVE-1
- Malmo: https://github.com/microsoft/malmo

---

**Resolution Date**: 2025-11-07
**Total Debug Time**: ~90 minutes
**Status**: COMPLETE ✅
