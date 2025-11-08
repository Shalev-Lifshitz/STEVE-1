# STEVE-1 Minecraft Server - Complete Setup Index

## Quick Navigation

### Start Here
1. **Status Overview**: `MINECRAFT_SETUP_VERIFICATION_COMPLETE.md` (Executive summary)
2. **Quick Commands**: `MINECRAFT_QUICK_COMMANDS.md` (Common tasks)
3. **Full Guide**: `MINECRAFT_VERIFICATION_README.md` (Comprehensive documentation)

### Need Help?
- **Troubleshooting**: `MINECRAFT_TROUBLESHOOTING_GUIDE.md` (10+ common issues with solutions)
- **Known Issues**: `MINECRAFT_ISSUE_TRACKER.md` (Current status and limitations)
- **This File**: `MINECRAFT_SETUP_INDEX.md` (Navigation guide)

---

## Quick Reference

### Health Check (30 seconds)
```bash
bash minecraft_health_check.sh
```

### Full Diagnostics (5 minutes)
```bash
conda activate steve1
python tests/minecraft_server_diagnostics.py
```

### Test Agent Connectivity
```bash
conda activate steve1
python tests/agent_environment_tester.py --heavy
```

---

## Current Status

**Overall**: OPERATIONAL
- MineRL 1.0.x: Working
- 12 Minecraft environments: Registered and accessible
- PyTorch 2.7.1: CUDA 11.8 available
- GPU (RTX 5070): 12.8GB VRAM available
- Disk Space: 94.4% used (LOW - needs cleanup)

**Critical Issues**: 0
**Warnings**: 6 (non-critical)

---

## File Organization

```
/home/neo/STEVE-1/
├── README.md                                    # Original project README
├── MINECRAFT_SETUP_INDEX.md                     # This file
├── MINECRAFT_SETUP_VERIFICATION_COMPLETE.md     # Completion summary
├── MINECRAFT_VERIFICATION_README.md             # Full documentation
├── MINECRAFT_QUICK_COMMANDS.md                  # Command reference
├── MINECRAFT_TROUBLESHOOTING_GUIDE.md           # Issue solutions
├── MINECRAFT_ISSUE_TRACKER.md                   # Status tracking
├── minecraft_health_check.sh                    # Quick health check
└── tests/
    ├── minecraft_server_diagnostics.py          # Comprehensive diagnostics
    ├── agent_environment_tester.py              # Connectivity testing
    ├── performance_profiler.py                  # Performance profiling
    └── test_offline_models.py                   # (existing)
```

---

## Documentation Guide

### For Different Users

**I just want to verify everything works:**
→ Run: `bash minecraft_health_check.sh`

**I need to understand what's installed:**
→ Read: `MINECRAFT_SETUP_VERIFICATION_COMPLETE.md` (5 min read)

**I want detailed instructions for common tasks:**
→ Use: `MINECRAFT_QUICK_COMMANDS.md` (reference card)

**I'm encountering an error:**
→ Check: `MINECRAFT_TROUBLESHOOTING_GUIDE.md` (search your error)

**I want complete documentation:**
→ Read: `MINECRAFT_VERIFICATION_README.md` (30 min read)

**I want to know current system status:**
→ Check: `MINECRAFT_ISSUE_TRACKER.md` (current state)

---

## Tools Description

### Diagnostic Scripts

| Tool | File | Purpose | Time | Run |
|------|------|---------|------|-----|
| Health Check | `minecraft_health_check.sh` | Quick status | 30s | `bash minecraft_health_check.sh` |
| Diagnostics | `tests/minecraft_server_diagnostics.py` | Full check | 5m | `python tests/minecraft_server_diagnostics.py` |
| Connection | `tests/agent_environment_tester.py` | Connectivity | 30s-5m | `python tests/agent_environment_tester.py --heavy` |
| Performance | `tests/performance_profiler.py` | Benchmarks | 30s-10m | `python tests/performance_profiler.py --quick` |

---

## Key Findings

### What Works
- ✓ MineRL environment creation and reset
- ✓ Action space and step execution
- ✓ Observation retrieval
- ✓ Multi-episode support
- ✓ CUDA acceleration
- ✓ Memory management
- ✓ Resource cleanup

### Known Limitations
- Disk space high (94.4% used) - needs cleanup
- xvfb not installed - install for headless mode
- Initial launch takes 30-60 seconds
- Java 21 instead of Java 8 - using workaround

### Performance Baselines
- Reset: 2-5s (subsequent)
- Step: 50-200ms (GPU)
- Memory: ~1.2GB per environment
- Throughput: 5-20 steps/second

---

## Getting Started

### 1. Initial Verification
```bash
# Quick check
bash /home/neo/STEVE-1/minecraft_health_check.sh
```

### 2. Review Setup
```bash
# Read completion summary
cat /home/neo/STEVE-1/MINECRAFT_SETUP_VERIFICATION_COMPLETE.md
```

### 3. Understand System
```bash
# Full diagnostics
conda activate steve1
python /home/neo/STEVE-1/tests/minecraft_server_diagnostics.py
```

### 4. Test Connectivity
```bash
# Test agent can connect
conda activate steve1
python /home/neo/STEVE-1/tests/agent_environment_tester.py --heavy
```

### 5. Create Agent
```bash
# Write your agent code
cat > my_agent.py << 'PYEOF'
import minerl
import gym

env = gym.make('MineRLObtainDiamond-v0')
obs = env.reset()

for step in range(1000):
    action = env.action_space.sample()
    obs, reward, done, info = env.step(action)
    if done:
        obs = env.reset()

env.close()
PYEOF

# Run with proper environment
conda activate steve1
python my_agent.py
```

---

## Troubleshooting Matrix

| Problem | Solution | Guide |
|---------|----------|-------|
| "No module named minerl" | Activate environment: `conda activate steve1` | Quick Commands |
| "Cannot connect to X server" | Install xvfb: `sudo apt-get install xvfb` | Troubleshooting Guide |
| Environment won't create | Clean disk space (need 2GB+) | Troubleshooting Guide |
| Steps are slow | Check: GPU vs CPU mode | Quick Commands |
| "Permission denied" | Fix permissions: `chmod -R u+rwx /home/neo/STEVE-1` | Troubleshooting Guide |
| Disk full errors | Clean up or expand storage | Issue Tracker |
| Java version warning | No action needed (workaround active) | Issue Tracker |
| CUDA warnings | Non-blocking, GPU still works | Issue Tracker |

---

## Performance Baseline

For reference when benchmarking:

```
Environment Reset: 2-5 seconds (after first launch)
Step Execution: 50-200 milliseconds per step
Throughput: 5-20 steps per second
Memory Usage: ~1.2GB per active environment
GPU Memory: 2-4GB per environment
```

If you see significantly different numbers, run:
```bash
conda activate steve1
python tests/performance_profiler.py --quick
```

---

## System Requirements

### Minimum
- Python 3.10+
- 4GB RAM
- 5GB disk space
- 2GB available for Minecraft

### Recommended
- Python 3.10
- 8GB+ RAM
- GPU with 2GB+ VRAM
- 10GB disk space
- 5GB+ available for Minecraft

### Current System
- Python: 3.10.19 ✓
- RAM: 16GB+ ✓
- GPU: RTX 5070 (12.8GB) ✓
- Disk: 1TB (94.4% full) ⚠
- Available: 5.5GB (marginal)

---

## Support Resources

### Included Documentation
1. `MINECRAFT_SETUP_VERIFICATION_COMPLETE.md` - Executive summary
2. `MINECRAFT_VERIFICATION_README.md` - Complete guide
3. `MINECRAFT_QUICK_COMMANDS.md` - Command reference
4. `MINECRAFT_TROUBLESHOOTING_GUIDE.md` - Issue solutions
5. `MINECRAFT_ISSUE_TRACKER.md` - Current status

### Diagnostic Tools
1. `minecraft_health_check.sh` - Quick status
2. `tests/minecraft_server_diagnostics.py` - Full diagnostics
3. `tests/agent_environment_tester.py` - Connectivity testing
4. `tests/performance_profiler.py` - Performance profiling

### Reports Generated
- `/tmp/minecraft_diagnostics_*.json` - Diagnostic results
- `/tmp/connection_test_*.json` - Connection test results
- `/tmp/performance_profile_*.json` - Performance metrics

---

## Next Steps

1. **Run Health Check** (30 seconds)
   ```bash
   bash minecraft_health_check.sh
   ```

2. **Read Summary** (5 minutes)
   - `MINECRAFT_SETUP_VERIFICATION_COMPLETE.md`

3. **Review Resources** (as needed)
   - `MINECRAFT_QUICK_COMMANDS.md` for common tasks
   - `MINECRAFT_TROUBLESHOOTING_GUIDE.md` for issues
   - `MINECRAFT_VERIFICATION_README.md` for complete info

4. **Deploy Agent** (when ready)
   - Create your agent code
   - Use provided examples from `MINECRAFT_QUICK_COMMANDS.md`
   - Monitor with provided diagnostic tools

---

## Quick Command Summary

```bash
# Health check (30s)
bash minecraft_health_check.sh

# Full diagnostics (5m)
conda activate steve1 && python tests/minecraft_server_diagnostics.py

# Test connectivity (5m+)
conda activate steve1 && python tests/agent_environment_tester.py --heavy

# Performance check (30s)
conda activate steve1 && python tests/performance_profiler.py --quick

# View latest report
cat /tmp/minecraft_diagnostics_*.json | python -m json.tool | head -100

# List available environments
conda activate steve1 && python -c "import minerl, gym; print([e for e in gym.envs.registry.env_specs.keys() if 'Mine' in e])"

# Create test script and run
conda activate steve1 && python -c "
import minerl, gym
env = gym.make('MineRLTreechop-v0')
obs = env.reset()
print('✓ Environment created and reset successfully!')
env.close()
"
```

---

## Status Summary

**Date**: November 7, 2025
**System**: OPERATIONAL
**Documentation**: COMPLETE
**Tools**: READY
**Agent Deployment**: AUTHORIZED

---

For detailed information, see `MINECRAFT_SETUP_VERIFICATION_COMPLETE.md`

For quick commands, see `MINECRAFT_QUICK_COMMANDS.md`

For troubleshooting, see `MINECRAFT_TROUBLESHOOTING_GUIDE.md`
