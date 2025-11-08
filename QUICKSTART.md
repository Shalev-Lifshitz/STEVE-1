# STEVE-1 Quick Start Guide

## Current Status

✅ **WORKING:**
- MineCLIP model loads and encodes text successfully
- CUDA/GPU support confirmed (RTX 5070 sm_120)
- MineDojo compatibility wrapper created
- MineRL import stubs implemented
- Development mode testing available

⚠️ **REQUIRES ACTION:**
- Full Minecraft environment needs Java 8 JDK
- Agent weights need to be downloaded

## Quick Test (No Environment Required)

Test that MineCLIP and the infrastructure work:

```bash
cd /home/neo/STEVE-1
source /home/neo/miniconda3/bin/activate steve1
python test_steve1_dev_mode.py
```

**Expected output**: MineCLIP loads and encodes text successfully

## Download STEVE-1 Weights

To use the full agent, download the pre-trained weights:

```bash
cd /home/neo/STEVE-1

# Create weights directories
mkdir -p weights/vpt weights/steve1

# Download VPT policy weights (required)
wget -O weights/vpt/2x.model [VPT_2X_MODEL_URL]

# Download STEVE-1 weights (required)
wget -O weights/steve1/steve1.weights [STEVE1_WEIGHTS_URL]
```

**Note**: Get download URLs from [STEVE-1 GitHub repository](https://github.com/Shalev-Lifshitz/STEVE-1)

## Option 1: Development Mode (Recommended First)

Test STEVE-1 without building Minecraft environment:

```bash
python test_steve1_dev_mode.py
```

**What this tests:**
- MineCLIP loading and text encoding
- Agent initialization and weight loading
- Inference with synthetic observations
- Multiple text prompt conditioning

**Use cases:**
- Model development and debugging
- Testing text conditioning
- Analyzing agent behavior
- Rapid prototyping

## Option 2: Full Minecraft Environment

To run STEVE-1 in actual Minecraft, you need to build the environment.

### Prerequisites

Install Java 8 JDK:

```bash
sudo apt update
sudo apt install openjdk-8-jdk
```

Verify installation:

```bash
/usr/lib/jvm/java-8-openjdk-amd64/bin/javac -version
# Should show: javac 1.8.x
```

### Set Java 8 for MineDojo

Before running any Minecraft environment code:

```bash
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH

# Verify
java -version  # Should show 1.8.x
```

### Test Environment

```bash
cd /home/neo/STEVE-1
source /home/neo/miniconda3/bin/activate steve1

# Set Java 8
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH

# Run environment test (takes 2-5 min on first run)
python test_minedojo_env_java8.py
```

**First run**: Minecraft/Malmo will compile (2-5 minutes)
**Subsequent runs**: Environment starts immediately

### Run STEVE-1 Agent

Once the environment works:

```bash
cd /home/neo/STEVE-1
source /home/neo/miniconda3/bin/activate steve1

# Set Java 8
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH

# Run agent with text prompt
python run_agent.py --prompt "walk forward and mine a tree"
```

## Files Created/Modified

### New Files
- `steve1/utils/minedojo_wrapper.py` - MineDojo→MineRL adapter
- `steve1/VPT/lib/minerl_stub.py` - MineRL import stub
- `test_steve1_dev_mode.py` - Development mode test
- `test_minedojo_env.py` - Basic environment test
- `test_minedojo_env_java8.py` - Environment test with Java 8
- `MINERL_ENVIRONMENT_SOLUTION.md` - Detailed solution guide
- `QUICKSTART.md` - This file

### Modified Files
- `steve1/utils/mineclip_agent_env_utils.py` - Uses MineDojo instead of MineRL
- `steve1/VPT/lib/actions.py` - Fallback to MineRL stub
- `.../minedojo/sim/Malmo/Minecraft/build.gradle` - Fixed MixinGradle dependency

## Troubleshooting

### MineCLIP fails to load
**Solution**: Check that PyTorch CUDA is working:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Agent weights not found
**Solution**: Download weights from STEVE-1 GitHub repository

### Environment fails with Java error
**Solutions**:
1. Ensure Java 8 JDK is installed (not just JRE)
2. Set JAVA_HOME before running:
   ```bash
   export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
   export PATH=$JAVA_HOME/bin:$PATH
   ```
3. Check Java version: `java -version` (should be 1.8.x)

### Environment hangs on first reset()
**Cause**: Minecraft compiling (first run only)
**Solution**: Wait 2-5 minutes for compilation to complete

### "Pack200" error
**Cause**: Wrong Java version (17/21 instead of 8)
**Solution**: Set JAVA_HOME to Java 8 (see above)

## Workflow Recommendations

### For Development
1. Start with development mode (no environment)
2. Test MineCLIP text encodings
3. Verify agent inference with synthetic observations
4. Once satisfied, proceed to full environment

### For Production
1. Install Java 8 JDK
2. Build environment once (takes 2-5 min)
3. Use pre-compiled environment for subsequent runs
4. Consider Docker for deployment isolation

## Additional Resources

- **STEVE-1 Paper**: https://arxiv.org/abs/2306.00937
- **STEVE-1 GitHub**: https://github.com/Shalev-Lifshitz/STEVE-1
- **MineDojo**: https://github.com/MineDojo/MineDojo
- **Solution Guide**: See `MINERL_ENVIRONMENT_SOLUTION.md` for detailed technical info

## Quick Commands Reference

```bash
# Activate environment
source /home/neo/miniconda3/bin/activate steve1

# Test MineCLIP only
python -c "from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig; m = load_mineclip_wconfig(); print('✓ MineCLIP loaded')"

# Test development mode
python test_steve1_dev_mode.py

# Test full environment (requires Java 8)
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH
python test_minedojo_env_java8.py

# Check Java version
java -version
```

## Support

For issues:
1. Check `MINERL_ENVIRONMENT_SOLUTION.md` for detailed troubleshooting
2. STEVE-1 issues: https://github.com/Shalev-Lifshitz/STEVE-1/issues
3. MineDojo issues: https://github.com/MineDojo/MineDojo/issues

---

**Last Updated**: 2025-11-07
**Environment**: steve1 conda env, Python 3.10, PyTorch nightly cu128, CUDA 12.8
**Hardware**: RTX 5070 (sm_120), Java 8/17/21 available
