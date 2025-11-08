# STEVE-1 Minecraft Server Troubleshooting Guide

## Quick Diagnostics

### Run Health Check
```bash
cd /home/neo/STEVE-1
bash minecraft_health_check.sh
```

### Run Full Diagnostics
```bash
cd /home/neo/STEVE-1
conda activate steve1
python tests/minecraft_server_diagnostics.py
```

### Test Agent Connectivity
```bash
cd /home/neo/STEVE-1
conda activate steve1
python tests/agent_environment_tester.py --heavy
```

### Profile Performance
```bash
cd /home/neo/STEVE-1
conda activate steve1
python tests/performance_profiler.py --quick
```

---

## Common Issues & Solutions

### Issue 1: "ModuleNotFoundError: No module named 'minerl'"

**Symptoms:**
```
ModuleNotFoundError: No module named 'minerl'
```

**Causes:**
- Wrong Python environment
- MineRL not installed
- Installation corrupted

**Solutions:**

1. Verify environment:
```bash
conda activate steve1
python -c "import minerl; print(minerl.__version__)"
```

2. Reinstall MineRL:
```bash
conda activate steve1
pip install minerl==1.0.1
```

3. Check sys.path:
```bash
python -c "import sys; print('\n'.join(sys.path))"
```

---

### Issue 2: "No DISPLAY variable" or "Cannot connect to X server"

**Symptoms:**
```
Cannot connect to X server
No DISPLAY variable set
```

**Causes:**
- Running in headless mode without xvfb
- Display server crashed
- Wrong DISPLAY variable

**Solutions:**

1. Install xvfb:
```bash
sudo apt-get update
sudo apt-get install xvfb
```

2. Test headless mode:
```bash
conda activate steve1
xvfb-run -a python tests/agent_environment_tester.py --heavy
```

3. Or run with virtual display:
```bash
export DISPLAY=:99
Xvfb :99 -screen 0 1024x768x24 &
python your_script.py
```

---

### Issue 3: "RuntimeError: No such file or directory" (Minecraft launch)

**Symptoms:**
```
RuntimeError: No such file or directory
[GameLauncher process failed with return code -1]
```

**Causes:**
- Minecraft launcher corrupted
- Java issues
- First-time setup not complete

**Solutions:**

1. Clean Minecraft directory:
```bash
rm -rf ~/.minecraft
# Minecraft will be re-downloaded on next run
```

2. Verify Java (even though we use workaround):
```bash
java -version
```

3. Try launching environment with more time:
```python
import gym
import os
os.environ['READTHEDOCS'] = 'True'  # Use workaround
env = gym.make('MineRLObtainDiamond-v0')
obs = env.reset()  # May take 30-60 seconds
```

---

### Issue 4: "gym.error.UnregisteredEnv: ... is not registered"

**Symptoms:**
```
gym.error.UnregisteredEnv: MineRLObtainDiamond-v0 is not registered
```

**Causes:**
- MineRL not imported before gym.make()
- MineRL environment registry not loaded
- Wrong environment name

**Solutions:**

1. Always import minerl first:
```python
import minerl  # Must be BEFORE gym.make()
import gym
env = gym.make('MineRLObtainDiamond-v0')
```

2. Check available environments:
```python
import minerl
import gym
envs = list(gym.envs.registry.env_specs.keys())
minecraft_envs = [e for e in envs if 'Mine' in e]
print(minecraft_envs)
```

3. Verify MineRL import worked:
```bash
python -c "import minerl; import gym; print([e for e in gym.envs.registry.env_specs.keys() if 'Mine' in e])"
```

---

### Issue 5: "CUDA out of memory"

**Symptoms:**
```
RuntimeError: CUDA out of memory
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**Causes:**
- GPU memory exhausted
- Multiple environments running
- Model too large for GPU
- Memory leak

**Solutions:**

1. Check CUDA memory:
```bash
conda activate steve1
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB')"
```

2. Force CPU mode:
```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
# Then import torch
import torch
print(f'Using CUDA: {torch.cuda.is_available()}')
```

3. Clear CUDA cache:
```python
import torch
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
```

4. Run multiple resets to warm up (garbage collection):
```python
import gym
env = gym.make('MineRLObtainDiamond-v0')
for _ in range(3):
    env.reset()
    env.close()
```

---

### Issue 6: "Timeout waiting for the game to start"

**Symptoms:**
```
TimeoutError: Timeout waiting for the game to start
Timeout waiting for minecraft server
```

**Causes:**
- Minecraft launcher is slow
- First-time setup
- System resource contention
- Display issues

**Solutions:**

1. Increase timeout:
```python
import os
os.environ['MALMO_PYTHON_TIMEOUT'] = '120'  # 120 seconds
import gym
env = gym.make('MineRLObtainDiamond-v0')
obs = env.reset()
```

2. Check system resources:
```bash
top -b -n 1 | head -20  # Check CPU and memory
free -h                  # Check available memory
```

3. Close other applications:
```bash
pkill minecraft  # Kill any zombie processes
pkill java      # Kill Java processes
```

4. Try with reduced graphics:
```python
import os
os.environ['MINECRAFT_LAUNCHER_PARAMETERS'] = '-Xms1024m -Xmx2048m'
```

---

### Issue 7: "Agent steps are very slow"

**Symptoms:**
```
Step execution taking >5 seconds
FPS < 1
```

**Causes:**
- CPU-only mode (slow rendering)
- GPU memory pressure
- Display rendering overhead
- Observation processing bottleneck

**Solutions:**

1. Profile performance:
```bash
conda activate steve1
python tests/performance_profiler.py --quick
```

2. Use headless rendering:
```bash
xvfb-run -a python your_script.py
```

3. Check if using CPU:
```python
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
```

4. Batch steps to reduce overhead:
```python
# Instead of:
for _ in range(100):
    obs, reward, done, info = env.step(action)

# Consider vectorized environments (if available)
```

---

### Issue 8: "Permission denied" errors

**Symptoms:**
```
PermissionError: [Errno 13] Permission denied
```

**Causes:**
- File permissions issues
- Directory not writable
- ~/.minecraft owned by different user

**Solutions:**

1. Fix directory permissions:
```bash
chmod -R u+rwx /home/neo/STEVE-1
chmod -R u+rwx /home/neo/.minecraft
```

2. Fix conda env permissions:
```bash
chmod -R u+rwx /home/neo/miniconda3/envs/steve1
```

3. Check file ownership:
```bash
ls -la /home/neo/STEVE-1
ls -la /home/neo/.minecraft
```

---

### Issue 9: "Environment won't reset after done=True"

**Symptoms:**
```
AttributeError: 'NoneType' object has no attribute...
Environment stops responding after episode ends
```

**Causes:**
- Not calling reset() after done
- Resource leak preventing reset
- Environment closed

**Solutions:**

1. Always reset after done:
```python
env = gym.make('MineRLObtainDiamond-v0')
obs = env.reset()

for step in range(1000):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)

    if done:
        obs = env.reset()  # CRITICAL: reset after done
```

2. Properly close and recreate:
```python
env.close()
env = gym.make('MineRLObtainDiamond-v0')
obs = env.reset()
```

3. Check for hanging processes:
```bash
pkill -f "minecraft"
pkill -f "java"
```

---

### Issue 10: "Memory grows unbounded during training"

**Symptoms:**
```
Memory usage increases continuously
Process uses 100GB+ after running
```

**Causes:**
- Observation buffer accumulation
- Experience replay not clearing
- Video recording not being cleared
- Episode data not deleted

**Solutions:**

1. Limit episode length:
```python
max_episode_steps = 1000
for step in range(max_episode_steps):
    # ... training code

obs = env.reset()  # Reset clears previous episode
```

2. Explicitly delete large objects:
```python
import gc
del observations
del episode_data
gc.collect()
```

3. Profile memory during run:
```bash
python tests/performance_profiler.py  # Detailed memory analysis
```

4. Use memory monitoring:
```python
import tracemalloc
tracemalloc.start()

# Your code here

current, peak = tracemalloc.get_traced_memory()
print(f"Current: {current / 1024 / 1024:.1f}MB")
print(f"Peak: {peak / 1024 / 1024:.1f}MB")
```

---

## Diagnostic Tools Reference

### Health Check Script
```bash
bash minecraft_health_check.sh
```
Quick overview of system status

### Comprehensive Diagnostics
```bash
python tests/minecraft_server_diagnostics.py
```
Detailed environment and dependency checks

### Connection Testing
```bash
# Lightweight tests
python tests/agent_environment_tester.py

# Full tests with environment launch
python tests/agent_environment_tester.py --heavy
```

### Performance Profiling
```bash
# Quick memory check
python tests/performance_profiler.py --quick

# Full profiling (5+ minutes)
python tests/performance_profiler.py
```

---

## Environment Information

### System Specs
```bash
uname -a                    # OS info
df -h                       # Disk space
free -h                     # Memory
lscpu                       # CPU info
nvidia-smi                  # GPU info (if NVIDIA GPU)
```

### Python Environment
```bash
conda activate steve1
python --version            # Python version
pip list | grep -E "gym|minerl|torch"  # Key packages
which python                # Python executable path
```

### Configuration Files
```
~/.minecraft/               # Minecraft data directory
~/.kiro/                   # Project configuration (if using Kiro)
/home/neo/STEVE-1/         # STEVE-1 source code
```

---

## Performance Baselines

### Expected Performance (GPU)
- Environment reset: 5-15 seconds (first time), 2-5 seconds (subsequent)
- Step execution: 50-200ms per step
- Throughput: 5-20 steps per second
- Memory: 500MB baseline + 500MB per environment

### Expected Performance (CPU)
- Environment reset: 15-30 seconds
- Step execution: 500-2000ms per step
- Throughput: 0.5-2 steps per second
- Memory: 300MB baseline + 300MB per environment

---

## Contact & Support

### Debug Information to Include
When reporting issues, include:
1. Output from `bash minecraft_health_check.sh`
2. Python version and environment info
3. Error message and full traceback
4. Steps to reproduce
5. System specs (CPU, GPU, RAM, OS)

### Quick Report Generation
```bash
python tests/minecraft_server_diagnostics.py > diag_report.txt 2>&1
python tests/agent_environment_tester.py > conn_report.txt 2>&1
```

---

## Known Limitations

1. **Minecraft Launch Time**: First environment creation takes 30-60 seconds
2. **Display Requirement**: Minecraft requires graphical rendering (use xvfb for headless)
3. **Java Compatibility**: Using READTHEDOCS workaround for Java 21
4. **Single Episode**: Only one active environment at a time (due to Minecraft constraints)
5. **Episode Reset**: Must call env.reset() after done=True

---

## Success Indicators

System is working correctly when:
- `bash minecraft_health_check.sh` shows all green checks
- `python tests/agent_environment_tester.py --heavy` completes without errors
- Environment creation takes 10-20 seconds
- Agent can execute 100+ steps per episode
- Memory stays stable during training

---

*Last Updated: November 7, 2025*
*STEVE-1 Version: 1.0*
