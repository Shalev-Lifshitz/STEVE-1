# MineRL Environment Setup Solution for STEVE-1

## Problem Summary

STEVE-1 requires a MineRL/Minecraft environment to run, but both MineRL and MineDojo face significant build challenges:

1. **MineRL Installation Failure**: Requires building MCP-Reborn from source with Gradle, which fails due to:
   - Deprecated MixinGradle dependency (dcfaf61) no longer available from jitpack.io
   - Java version conflicts (requires Java 8, but system has Java 17/21)
   - Missing MCP-Reborn directory after installation

2. **MineDojo Installation Works BUT Runtime Fails**: MineDojo installs successfully but fails at runtime:
   - Gradle build requires `java.util.jar.Pack200` class (removed in Java 14+)
   - ForgeGradle requires Java 8 JDK (only Java 8 JRE is installed)
   - Minecraft/Malmo compilation fails on first `env.reset()`

3. **Root Cause**: Legacy Minecraft modding infrastructure (Forge 1.11, Gradle 4.x) is incompatible with modern Java versions

## Solutions Implemented

### Solution 1: MineDojo Compatibility Wrapper (✓ Completed)

**Files Created**:
- `/home/neo/STEVE-1/steve1/utils/minedojo_wrapper.py` - Provides MineRL-compatible API using MineDojo
- `/home/neo/STEVE-1/steve1/VPT/lib/minerl_stub.py` - Stub for MineRL imports to avoid dependency

**Files Modified**:
- `/home/neo/STEVE-1/steve1/utils/mineclip_agent_env_utils.py` - Updated to use MineDojo wrapper
- `/home/neo/STEVE-1/steve1/VPT/lib/actions.py` - Added fallback to MineRL stub

**Status**: Code changes complete, but runtime requires Minecraft/Malmo build

### Solution 2: Gradle Configuration Fix (⚠️ Partial)

**File Modified**:
- `/home/neo/miniconda3/envs/steve1/lib/python3.10/site-packages/minedojo/sim/Malmo/Minecraft/build.gradle`

**Changes**:
- Added SpongePowered Maven repository
- Changed MixinGradle from broken `com.github.SpongePowered:MixinGradle:dcfaf61` to `org.spongepowered:mixingradle:0.6-SNAPSHOT`

**Status**: Fixes MixinGradle dependency but still fails due to Java version mismatch

## Recommended Solutions

### Option A: Install Java 8 JDK (Recommended for Full Functionality)

Install Java 8 JDK alongside existing Java versions:

```bash
# Install Java 8 JDK
sudo apt update
sudo apt install openjdk-8-jdk

# Verify installation
/usr/lib/jvm/java-8-openjdk-amd64/bin/javac -version

# Set Java 8 for MineDojo only (don't change system default)
```

Then test the environment:

```bash
cd /home/neo/STEVE-1
source /home/neo/miniconda3/bin/activate steve1

# Set Java 8 before running
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH

# Test environment
python test_minedojo_env_java8.py
```

**Pros**:
- Full Minecraft environment functionality
- Can test STEVE-1 with real Minecraft gameplay
- Required for final deployment

**Cons**:
- Requires sudo access
- First run takes 2-5 minutes to compile Minecraft
- Requires ~2GB disk space for Minecraft/Malmo build artifacts

### Option B: Use Pre-trained Agent Without Environment (Development Mode)

For model development, testing, and debugging without environment:

```python
# Load agent without environment
from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig, load_model_parameters
from steve1.MineRLConditionalAgent import MineRLConditionalAgent
from steve1.config import DEVICE
import gym

# Load MineCLIP
mineclip = load_mineclip_wconfig()

# Load agent (without requiring real environment)
agent_policy_kwargs, agent_pi_head_kwargs = load_model_parameters('weights/vpt/2x.model')

# Create minimal env just for agent initialization
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
env = MineDojoToMineRLWrapper(image_size=(640, 360))

# Create agent
agent = MineRLConditionalAgent(
    env,
    device=DEVICE,
    policy_kwargs=agent_policy_kwargs,
    pi_head_kwargs=agent_pi_head_kwargs
)
agent.load_weights('weights/steve1/steve1.weights')
agent.reset(cond_scale=6.0)
```

Then test with synthetic or pre-recorded observations without calling `env.reset()`.

**Pros**:
- No Minecraft build required
- Faster development iteration
- Can test model inference, MineCLIP embeddings, agent actions

**Cons**:
- Cannot test in real Minecraft environment
- No actual gameplay validation

### Option C: Use Docker with Pre-built Malmo (Advanced)

Use a Docker container with pre-built Minecraft/Malmo:

```bash
# Pull MineDojo Docker image (if available)
docker pull minedojo/minedojo:latest

# Or build custom image with Java 8 and pre-compiled Malmo
```

**Pros**:
- Isolated environment with correct Java version
- Pre-built Malmo artifacts
- No system dependency conflicts

**Cons**:
- Requires Docker setup
- May need GPU passthrough configuration for CUDA
- More complex deployment

### Option D: Use Recorded Trajectories (Testing Only)

For initial testing, use pre-recorded Minecraft trajectories instead of live environment:

```python
import numpy as np
from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env

# Load models without environment
mineclip, agent = load_models()  # Custom function without env.reset()

# Load pre-recorded observations
observations = np.load('recorded_trajectory.npz')

# Test agent on recorded data
for obs in observations:
    text_cond = "walk forward and mine a tree"
    mineclip_embed = mineclip.encode_text([text_cond])[0]

    action = agent.get_action(obs, mineclip_embed)
    print(f"Action: {action}")
```

**Pros**:
- No environment required
- Fast testing
- Reproducible results

**Cons**:
- Cannot generate new experiences
- Limited to recorded scenarios

## Current Status

**Working**:
- ✓ MineCLIP model loads successfully
- ✓ STEVE-1 agent weights load successfully
- ✓ MineDojo wrapper created with MineRL-compatible API
- ✓ Action space and observation space defined correctly
- ✓ MineRL import stubs created to avoid hard dependency

**Blocked**:
- ✗ MineDojo environment `reset()` fails due to Minecraft/Malmo build errors
- ✗ Java 8 JDK not installed (only JRE available)
- ✗ ForgeGradle incompatible with Java 17/21

## Next Steps

### Immediate (Choose One):

1. **For Full Functionality**: Install Java 8 JDK (requires sudo)
   ```bash
   sudo apt install openjdk-8-jdk
   ```

2. **For Development**: Use Option B (Development Mode) to test agent/MineCLIP without environment

3. **For Testing**: Use Option D (Recorded Trajectories) with pre-recorded Minecraft gameplay

### After Environment Works:

1. Test basic environment operations:
   ```bash
   python test_minedojo_env_java8.py
   ```

2. Test STEVE-1 agent with simple tasks:
   ```bash
   python run_agent.py --prompt "walk forward"
   ```

3. Integrate with your existing MLM infrastructure

## Technical Details

### Environment Wrapper Interface

The `MineDojoToMineRLWrapper` provides:

```python
class MineDojoToMineRLWrapper(gym.Env):
    def reset(self) -> Dict[str, np.ndarray]
    def step(self, action: Dict) -> Tuple[Dict, float, bool, Dict]
    def seed(self, seed: int) -> List[int]
    def close(self) -> None
    def render(self, mode='rgb_array') -> np.ndarray

    # Attributes for compatibility
    action_space: gym.spaces.Dict
    observation_space: gym.spaces.Dict
    task: object  # Mock task with ENV_KWARGS attributes
```

### Action Space

23 discrete/continuous actions matching MineRL:
- Movement: forward, back, left, right, jump, sneak, sprint
- Camera: continuous 2D (pitch, yaw)
- Interactions: attack, use, drop, pickItem
- Inventory: inventory, swapHands, hotbar.1-9
- System: ESC

### Observation Space

Dict with single key:
- `pov`: RGB image (H, W, 3) uint8, configurable resolution (default 640x360)

## Files Reference

**Created**:
- `steve1/utils/minedojo_wrapper.py` - MineDojo→MineRL adapter
- `steve1/VPT/lib/minerl_stub.py` - MineRL import stub
- `test_minedojo_env.py` - Environment test suite
- `test_minedojo_env_java8.py` - Environment test with Java 8 setup
- `MINERL_ENVIRONMENT_SOLUTION.md` - This document

**Modified**:
- `steve1/utils/mineclip_agent_env_utils.py` - Use MineDojo wrapper
- `steve1/VPT/lib/actions.py` - Fallback to MineRL stub
- `.../minedojo/sim/Malmo/Minecraft/build.gradle` - Fixed MixinGradle dependency

## Troubleshooting

### Error: "java.util.jar.Pack200" NoClassDefFoundError
**Cause**: Java 17+ removed Pack200 (deprecated since Java 11)
**Solution**: Use Java 8 for Minecraft/Malmo build

### Error: "MixinGradle:dcfaf61" not found
**Cause**: JitPack no longer hosts this old commit
**Solution**: Already fixed in build.gradle (use org.spongepowered repo)

### Error: "Minecraft process finished unexpectedly"
**Cause**: Gradle build failed during Malmo compilation
**Solution**: Check Java version, ensure Java 8 JDK installed

### Environment hangs on first `reset()`
**Cause**: Minecraft compilation in progress (first run only)
**Solution**: Wait 2-5 minutes for compilation to complete

## Contact & Support

For issues with this setup:
1. Check STEVE-1 GitHub issues: https://github.com/Shalev-Lifshitz/STEVE-1/issues
2. Check MineDojo issues: https://github.com/MineDojo/MineDojo/issues
3. STEVE-1 requires MineRL 1.0.1 compatibility

---

**Document Version**: 1.0
**Last Updated**: 2025-11-07
**Environment**: steve1 conda env, Python 3.10, PyTorch nightly cu128
