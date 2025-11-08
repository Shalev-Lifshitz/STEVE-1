# STEVE-1 Minecraft - Quick Commands Reference

## Essential Commands

### Health Check (30 seconds)
```bash
cd /home/neo/STEVE-1
bash minecraft_health_check.sh
```

### Full Diagnostics (5 minutes)
```bash
conda activate steve1
python tests/minecraft_server_diagnostics.py
```

### Test Connectivity
```bash
conda activate steve1
python tests/agent_environment_tester.py --heavy
```

### Performance Check
```bash
conda activate steve1
python tests/performance_profiler.py --quick
```

---

## Common Tasks

### Verify Installation
```bash
# Basic import test
conda activate steve1
python -c "import minerl, gym; print('✓ All packages working!')"

# List available environments
python -c "import minerl, gym; envs = [e for e in gym.envs.registry.env_specs.keys() if 'Mine' in e]; print(f'Found {len(envs)} environments'); print('\n'.join(envs))"

# Check CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
```

### Create Simple Test Script
```bash
cat > /tmp/test_minecraft.py << 'EOF'
import minerl
import gym

env = gym.make('MineRLTreechop-v0')
obs = env.reset()
print(f"Environment created! Obs shape: {obs.shape if hasattr(obs, 'shape') else type(obs)}")

for step in range(10):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)
    print(f"Step {step}: reward={reward}, done={done}")
    if done:
        obs = env.reset()

env.close()
print("✓ Test completed successfully!")
EOF

conda activate steve1
python /tmp/test_minecraft.py
```

### Run Multiple Episodes
```bash
cat > /tmp/multi_episode.py << 'EOF'
import minerl
import gym

env = gym.make('MineRLTreechop-v0')

for episode in range(3):
    print(f"\nEpisode {episode+1}...")
    obs = env.reset()
    step_count = 0

    for step in range(100):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        step_count += 1

        if done:
            print(f"  Done after {step_count} steps")
            break

    if not done:
        print(f"  Max steps reached (100)")

env.close()
print("\n✓ All episodes completed!")
EOF

conda activate steve1
python /tmp/multi_episode.py
```

---

## Debugging Commands

### Check Environment
```bash
# Python version
python --version

# Conda environment
conda info --envs
which python

# Environment path
python -c "import sys; print('\n'.join(sys.path))"
```

### Check Disk Space
```bash
# Overall usage
df -h /home/neo

# Detailed breakdown
du -sh /home/neo/*

# Minecraft data size
du -sh ~/.minecraft
```

### Check Processes
```bash
# Show Java/Minecraft processes
ps aux | grep -E "java|minecraft"

# Monitor resource usage
top -b -n 1 | head -20

# Kill stuck processes
pkill -f minecraft
pkill java
```

### Check GPU Status
```bash
# NVIDIA GPU info
nvidia-smi

# Monitor continuously
nvidia-smi -l 1

# Memory usage
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,nounits,noheader
```

### System Information
```bash
# Full system info
uname -a
lsb_release -a

# CPU info
lscpu

# Memory info
free -h
vmstat

# Display configuration
echo $DISPLAY
xdpyinfo 2>/dev/null | grep -E "dimensions|depth"
```

---

## Troubleshooting Commands

### No Module Found Error
```bash
# Verify environment activated
conda activate steve1

# Verify Python path
which python
python -c "import sys; print(sys.executable)"

# Test import
python -c "import minerl"

# Reinstall if needed
pip install minerl==1.0.1
```

### Display Issues
```bash
# Check display
echo $DISPLAY

# Check xvfb
which xvfb-run

# Install if needed
sudo apt-get update
sudo apt-get install xvfb

# Test headless
xvfb-run -a python tests/agent_environment_tester.py --heavy
```

### Disk Space Issues
```bash
# Check usage
df -h /home/neo

# Find large files/dirs
du -sh /home/neo/* | sort -hr | head -10

# Clean Minecraft cache
rm -rf ~/.minecraft

# Clean Python cache
find /home/neo/STEVE-1 -type d -name __pycache__ -exec rm -rf {} +

# Clean conda cache
conda clean --all
```

### Memory Issues
```bash
# Check memory usage
free -h

# Monitor process
watch -n 1 'ps aux | grep python | head -5'

# Check for memory leaks
python -c "
import tracemalloc
tracemalloc.start()

# Your code here

current, peak = tracemalloc.get_traced_memory()
print(f'Current: {current / 1024 / 1024:.1f}MB')
print(f'Peak: {peak / 1024 / 1024:.1f}MB')
tracemalloc.stop()
"
```

### CUDA Issues
```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Force CPU mode
CUDA_VISIBLE_DEVICES=-1 python your_script.py

# Clear GPU cache
python -c "import torch; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()"

# Check GPU memory
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

### Timeout Issues
```bash
# Increase timeout
export MALMO_PYTHON_TIMEOUT=180

# Check system resources while launching
watch -n 1 'free -h && nvidia-smi'

# Test with timeout in Python
import signal

def timeout_handler(signum, frame):
    raise TimeoutError("Timeout!")

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(60)  # 60 second timeout

try:
    # Your code here
    pass
finally:
    signal.alarm(0)  # Cancel timeout
```

---

## Performance Benchmarking

### Quick Reset Benchmark
```bash
python -c "
import time
import gym
import minerl

env = gym.make('MineRLTreechop-v0')

for i in range(3):
    start = time.time()
    obs = env.reset()
    elapsed = time.time() - start
    print(f'Reset {i+1}: {elapsed:.2f}s')

env.close()
"
```

### Step Execution Benchmark
```bash
python -c "
import time
import gym
import minerl

env = gym.make('MineRLTreechop-v0')
obs = env.reset()

times = []
for i in range(50):
    action = env.action_space.sample()
    start = time.time()
    obs, reward, done, info = env.step(action)
    times.append(time.time() - start)
    if done:
        obs = env.reset()

import statistics
print(f'Min: {min(times)*1000:.2f}ms')
print(f'Max: {max(times)*1000:.2f}ms')
print(f'Avg: {statistics.mean(times)*1000:.2f}ms')
print(f'Std: {statistics.stdev(times)*1000:.2f}ms')
print(f'FPS: {1/statistics.mean(times):.1f}')

env.close()
"
```

### Memory Profile
```bash
python -c "
import gc
import psutil
import os

process = psutil.Process(os.getpid())

# Baseline
gc.collect()
baseline = process.memory_info().rss / (1024*1024)
print(f'Baseline: {baseline:.1f}MB')

# Import minerl
import minerl
import gym

after_import = process.memory_info().rss / (1024*1024)
print(f'After import: {after_import:.1f}MB (+{after_import-baseline:.1f}MB)')

# Create environment
env = gym.make('MineRLTreechop-v0')
after_create = process.memory_info().rss / (1024*1024)
print(f'After create: {after_create:.1f}MB (+{after_create-after_import:.1f}MB)')

# Reset
obs = env.reset()
after_reset = process.memory_info().rss / (1024*1024)
print(f'After reset: {after_reset:.1f}MB (+{after_reset-after_create:.1f}MB)')

env.close()
"
```

---

## Useful Environment Variables

```bash
# Use Java workaround for Java 21
export READTHEDOCS=True

# Disable W&B logging
export WANDB_DISABLED=true

# Set display for headless
export DISPLAY=:99

# Increase timeout
export MALMO_PYTHON_TIMEOUT=120

# Reduce Minecraft graphics
export MINECRAFT_LAUNCHER_PARAMETERS="-Xms1024m -Xmx2048m"

# Force CPU mode
export CUDA_VISIBLE_DEVICES=-1

# Suppress TensorFlow GPU warnings
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Allow CUDA memory growth
export CUDA_LAUNCH_BLOCKING=1
```

## Usage Examples

```bash
# Run with all variables set
export READTHEDOCS=True
export WANDB_DISABLED=true
conda activate steve1
python your_script.py
```

---

## Report Generation

```bash
# Generate all diagnostics
bash minecraft_health_check.sh > /tmp/health_$(date +%s).txt 2>&1

# Run full diagnostics with report
conda activate steve1
python tests/minecraft_server_diagnostics.py

# Save connection test report
python tests/agent_environment_tester.py --heavy --report /tmp/connection_test_$(date +%s).json

# View latest report
cat /tmp/minecraft_diagnostics_*.json | python -m json.tool | head -100
```

---

## One-Liners

```bash
# Check if everything works
conda activate steve1 && python -c "import minerl, gym; env = gym.make('MineRLTreechop-v0'); obs = env.reset(); print('✓ WORKING'); env.close()"

# List all tests
ls -la /home/neo/STEVE-1/tests/

# Run all diagnostics
bash /home/neo/STEVE-1/minecraft_health_check.sh && python /home/neo/STEVE-1/tests/minecraft_server_diagnostics.py

# Check GPU
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader

# Clean up old reports
rm /tmp/minecraft_diagnostics_*.json /tmp/connection_test_*.json /tmp/performance_profile_*.json

# Monitor during training
watch -n 2 'nvidia-smi && free -h && echo "---" && ps aux | grep python | head -3'
```

---

## File Locations

```
/home/neo/STEVE-1/                    # Main project directory
├── minecraft_health_check.sh          # Quick health check
├── tests/                             # Test suite
│   ├── minecraft_server_diagnostics.py
│   ├── agent_environment_tester.py
│   └── performance_profiler.py
├── MINECRAFT_VERIFICATION_README.md   # Full documentation
├── MINECRAFT_TROUBLESHOOTING_GUIDE.md # Issue solutions
├── MINECRAFT_ISSUE_TRACKER.md         # Status tracking
└── MINECRAFT_QUICK_COMMANDS.md        # This file

/tmp/                                  # Reports directory
├── minecraft_diagnostics_*.json
├── connection_test_*.json
└── performance_profile_*.json

~/.minecraft/                          # Minecraft data
```

---

## Quick Reference Card

| Task | Command |
|------|---------|
| Health check | `bash minecraft_health_check.sh` |
| Full diagnostics | `python tests/minecraft_server_diagnostics.py` |
| Connection test | `python tests/agent_environment_tester.py --heavy` |
| Performance profile | `python tests/performance_profiler.py --quick` |
| Check environments | `python -c "import minerl, gym; print([e for e in gym.envs.registry.env_specs.keys() if 'Mine' in e])"` |
| Check CUDA | `python -c "import torch; print(torch.cuda.is_available())"` |
| Monitor GPU | `watch nvidia-smi` |
| Disk usage | `df -h /home/neo` |
| Kill processes | `pkill -f minecraft; pkill java` |
| View report | `cat /tmp/minecraft_diagnostics_*.json` |

---

*Quick Reference Card - November 7, 2025*
*STEVE-1 Minecraft Server Status: OPERATIONAL*
