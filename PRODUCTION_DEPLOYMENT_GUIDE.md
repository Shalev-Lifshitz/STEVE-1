# STEVE-1 Production Deployment Guide

**Last Updated:** 2025-11-07
**Environment:** RTX 5070 GPU, Python 3.10, PyTorch 2.10.0.dev

## Table of Contents

1. [Quick Start](#quick-start)
2. [Initial Setup](#initial-setup)
3. [Deployment Verification](#deployment-verification)
4. [Running Agents](#running-agents)
5. [Monitoring & Management](#monitoring--management)
6. [Troubleshooting](#troubleshooting)
7. [Production Operations](#production-operations)
8. [Emergency Procedures](#emergency-procedures)

---

## Quick Start

For the fastest path to running an agent:

```bash
# 1. Activate environment
conda activate steve1

# 2. Quick health check and run
./deploy/quick_start.sh "build a house"
```

That's it! The script handles health checks and execution.

---

## Initial Setup

### Prerequisites

- **GPU:** NVIDIA GPU with 8GB+ VRAM (RTX 5070 recommended)
- **CUDA:** 11.7 or compatible
- **Java:** JDK 8 (required for MineRL/Minecraft)
- **Conda:** Miniconda or Anaconda installed

### 1. Create Environment

#### Option A: From environment.yml (Recommended)

```bash
cd /home/neo/STEVE-1
conda env create -f environment.yml
conda activate steve1
```

#### Option B: From requirements.txt

```bash
conda create -n steve1 python=3.10
conda activate steve1
pip install -r requirements.txt
```

### 2. Verify Critical Dependencies

The most critical dependency is **x-transformers version 0.27.1**:

```bash
# Verify x-transformers version
conda activate steve1
pip show x-transformers | grep Version
# Should show: Version: 0.27.1

# Test MineCLIP import
python -c "from x_transformers.x_transformers import ContinuousTransformerWrapper; print('SUCCESS')"
```

If x-transformers is not 0.27.1:

```bash
pip install x-transformers==0.27.1 --force-reinstall
```

### 3. Configure Java 8

MineRL requires Java 8 JDK:

```bash
# Set JAVA_HOME in your shell profile
export JAVA_HOME=/path/to/java8
export PATH=$JAVA_HOME/bin:$PATH

# Verify
java -version  # Should show 1.8.x
```

### 4. Verify Model Weights

Ensure all model weights are present:

```
data/weights/
├── vpt/
│   ├── 2x.model
│   └── rl-from-foundation-2x.weights
├── steve1/
│   ├── steve1.weights
│   └── steve1_prior.pt
└── mineclip/
    └── attn.pth
```

---

## Deployment Verification

### Full Production Deployment Check

Run the comprehensive deployment script:

```bash
cd /home/neo/STEVE-1
./deploy/production_deploy.sh
```

This script performs:
- ✅ Environment activation
- ✅ Dependency verification
- ✅ GPU detection and testing
- ✅ Model weight validation
- ✅ MineCLIP loading test
- ✅ Health checks

**Expected output:**
```
===============================================
  Deployment Status: READY
===============================================
✓ System is ready for production deployment
```

### Manual Health Check

For a quick health check without full deployment:

```bash
conda activate steve1
python deploy/health_check.py
```

This runs 9 critical checks:
1. Python version (3.10+)
2. PyTorch version (2.0+)
3. CUDA availability
4. GPU memory (8GB+ recommended)
5. Java 8 JDK installation
6. Model weights presence
7. Disk space (10GB+ recommended)
8. steve1 module import
9. MineCLIP loading

---

## Running Agents

### Single Agent (Simplest)

```bash
# Quick start (includes health check)
./deploy/quick_start.sh "your prompt here"

# Or directly with launcher
python deploy/launcher.py --prompt "build a house"
```

### Custom Configuration

```bash
python deploy/launcher.py \
    --prompt "mine diamonds" \
    --config deploy/config/production.yaml \
    --agent-id custom_agent_001
```

### Batch Mode

Create a file with prompts (one per line):

```bash
# prompts.txt
build a house
mine diamonds
create a farm
collect wood
```

Run batch:

```bash
python deploy/launcher.py --batch prompts.txt
```

### Agent Configuration

Edit `deploy/config/production.yaml` to customize:

```yaml
agent:
  gameplay_length: 1000      # Steps per episode
  text_cond_scale: 6.0       # Text conditioning strength
  seed: 0                    # Random seed

recording:
  enabled: true              # Record video
  fps: 20                    # Video FPS
  resolution: [640, 360]     # Video resolution
  output_dir: "videos"       # Output directory
```

---

## Monitoring & Management

### Real-Time Dashboard

Launch the interactive dashboard:

```bash
python deploy/dashboard.py
```

**Features:**
- Live CPU/GPU usage with progress bars
- Memory utilization tracking
- GPU temperature monitoring
- Active agent status
- Real-time step counters

**Controls:**
- Auto-refreshes every 2 seconds
- Press `Ctrl+C` to exit

### System Monitoring

Monitor system resources:

```bash
# Continuous monitoring (5-second intervals)
python deploy/monitor.py --watch --interval 5

# One-time status check
python deploy/monitor.py

# Generate performance report
python deploy/monitor.py --report 20251107
```

### Process Management

Manage long-running agents with the process manager:

```bash
# List managed processes
python deploy/process_manager.py list

# Start managed process
python deploy/process_manager.py start \
    --id agent_prod_001 \
    --command "python deploy/launcher.py --prompt 'build castle'"

# Stop process
python deploy/process_manager.py stop --id agent_prod_001

# Restart process
python deploy/process_manager.py restart --id agent_prod_001

# Auto-monitor and restart failed processes
python deploy/process_manager.py monitor --interval 10
```

### Auto-Recovery System

Run the auto-recovery daemon for automatic issue detection and recovery:

```bash
python deploy/auto_recovery.py --interval 30
```

**Monitors:**
- GPU memory leaks → Auto-clears cache
- Low disk space → Cleans old logs
- High memory usage → Logs warnings
- CPU temperature → Alerts if overheating
- Zombie processes → Detects and reports

**Recovery log:** `logs/recovery.jsonl`

---

## Troubleshooting

### Issue: x-transformers Import Error

**Symptom:**
```
AttributeError: 'ContinuousTransformerWrapper' not found
```

**Solution:**
```bash
conda activate steve1
pip install x-transformers==0.27.1 --force-reinstall
python -c "from x_transformers.x_transformers import ContinuousTransformerWrapper; print('FIXED')"
```

### Issue: CUDA Out of Memory

**Symptom:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**

1. **Clear GPU cache:**
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

2. **Reduce batch size or resolution in config:**
   ```yaml
   recording:
     resolution: [320, 180]  # Smaller resolution
   ```

3. **Run auto-recovery:**
   ```bash
   python deploy/auto_recovery.py
   ```

### Issue: Java Not Found

**Symptom:**
```
java.lang.UnsatisfiedLinkError: no jvm in java.library.path
```

**Solution:**
```bash
# Set JAVA_HOME
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
export PATH=$JAVA_HOME/bin:$PATH

# Verify
java -version
```

Add to `~/.bashrc` for persistence.

### Issue: Model Weights Not Found

**Symptom:**
```
FileNotFoundError: data/weights/steve1/steve1.weights not found
```

**Solution:**

Download weights from the STEVE-1 repository:
```bash
cd data/weights
# Follow download instructions from STEVE-1 GitHub
```

### Issue: Low FPS / Slow Execution

**Causes & Solutions:**

1. **CPU bottleneck:**
   - Check CPU usage with dashboard
   - Close background processes

2. **GPU not utilized:**
   ```python
   import torch
   print(torch.cuda.is_available())  # Should be True
   ```

3. **Headless display issues:**
   ```bash
   export DISPLAY=""  # Disable display
   ```

### Issue: Agent Hangs / Freezes

**Solutions:**

1. **Monitor with dashboard:**
   ```bash
   python deploy/dashboard.py
   ```

2. **Check logs:**
   ```bash
   tail -f logs/launcher_*.log
   ```

3. **Gracefully stop with Ctrl+C** (signal handler allows cleanup)

4. **Force kill if needed:**
   ```bash
   pkill -f "launcher.py"
   ```

---

## Production Operations

### Daily Operations Checklist

**Before Running Agents:**
1. ✅ Run health check: `python deploy/health_check.py`
2. ✅ Check disk space: `df -h .`
3. ✅ Verify GPU available: `nvidia-smi`
4. ✅ Start monitoring: `python deploy/dashboard.py`

**During Execution:**
1. Monitor dashboard for issues
2. Check agent_status.json for progress
3. Watch GPU temperature (keep under 85°C)
4. Ensure disk space sufficient for video recording

**After Completion:**
1. Review generated videos in `videos/`
2. Check logs for errors
3. Clean up old logs if needed
4. Archive important videos

### Log Management

**Log locations:**
- `logs/deployment_*.log` - Deployment logs
- `logs/launcher_*.log` - Agent execution logs
- `logs/agent_status.json` - Current agent status
- `logs/recovery.jsonl` - Auto-recovery actions
- `logs/metrics/system_*.jsonl` - System metrics

**Cleanup old logs:**
```bash
# Delete logs older than 7 days
find logs/ -name "*.log" -mtime +7 -delete
find logs/metrics/ -name "*.jsonl" -mtime +7 -delete
```

Or use auto-recovery cleanup:
```bash
python deploy/auto_recovery.py
```

### Performance Optimization

**GPU optimization:**
```python
# In production config
environment:
  cuda_visible_devices: 0  # Use specific GPU
```

**Memory optimization:**
```yaml
agent:
  gameplay_length: 500  # Shorter episodes = less memory
```

**Recording optimization:**
```yaml
recording:
  resolution: [320, 180]  # Lower resolution = faster
  fps: 15                 # Lower FPS = smaller files
```

### Backup & Recovery

**Backup critical files:**
```bash
# Model weights
tar -czf steve1_weights_backup.tar.gz data/weights/

# Configuration
cp deploy/config/production.yaml deploy/config/production.yaml.backup

# Agent results
tar -czf agent_results_$(date +%Y%m%d).tar.gz videos/ logs/
```

**Restore environment:**
```bash
# From environment.yml
conda env create -f environment.yml --force

# From requirements.txt
pip install -r requirements.txt --force-reinstall
```

---

## Emergency Procedures

### Complete System Freeze

```bash
# 1. Find all STEVE-1 processes
ps aux | grep steve1

# 2. Kill gracefully (SIGTERM)
pkill -TERM -f "launcher.py"
pkill -TERM -f "monitor.py"

# 3. If still running, force kill (SIGKILL)
pkill -KILL -f python

# 4. Clean up GPU memory
nvidia-smi --gpu-reset  # Use with caution - resets GPU
```

### GPU Locked / Unresponsive

```bash
# 1. Check GPU status
nvidia-smi

# 2. Kill processes using GPU
sudo fuser -v /dev/nvidia*

# 3. Reset CUDA context
python -c "import torch; torch.cuda.empty_cache()"

# 4. Last resort: Reset GPU driver
sudo rmmod nvidia_uvm
sudo modprobe nvidia_uvm
```

### Disk Full

```bash
# 1. Check disk usage
df -h .
du -sh logs/ videos/

# 2. Clean up videos
rm -rf videos/*

# 3. Clean up logs
rm -rf logs/*.log
rm -rf logs/metrics/*.jsonl

# 4. Clean conda cache
conda clean --all
```

### Corrupted Environment

```bash
# 1. Export working package list
conda list --export > packages_backup.txt

# 2. Remove corrupted environment
conda env remove -n steve1

# 3. Recreate from environment.yml
conda env create -f environment.yml

# 4. Verify deployment
./deploy/production_deploy.sh
```

---

## Production Best Practices

### Security

1. **Never commit sensitive data:**
   - Model weights (too large)
   - Generated videos (potentially sensitive)
   - System logs with paths

2. **Restrict access to deployment scripts:**
   ```bash
   chmod 700 deploy/*.sh
   chmod 700 deploy/*.py
   ```

3. **Use environment variables for sensitive config:**
   ```bash
   export STEVE1_API_KEY="your-key-here"
   ```

### Reliability

1. **Always use health checks before deployment**
2. **Run auto-recovery in production**
3. **Monitor GPU temperature continuously**
4. **Set up log rotation**
5. **Implement alerting for failures**

### Performance

1. **Profile agent execution:**
   ```bash
   python -m cProfile -o profile.stats deploy/launcher.py --prompt "test"
   ```

2. **Monitor resource usage:**
   ```bash
   python deploy/monitor.py --watch
   ```

3. **Benchmark different configurations:**
   ```bash
   python deploy/benchmark.py
   ```

### Maintenance

**Weekly:**
- Review logs for errors
- Clean up old videos
- Check disk space
- Update dependencies (if stable)

**Monthly:**
- Full system backup
- Performance benchmarking
- Dependency audit
- Security review

---

## Architecture Reference

### Deployment Stack

```
┌─────────────────────────────────────────┐
│         STEVE-1 Agent Runtime           │
├─────────────────────────────────────────┤
│  launcher.py (Agent Lifecycle Manager)  │
│  ├─ Model Loading (MineCLIP, VPT)      │
│  ├─ Environment Setup (MineRL)          │
│  ├─ Agent Execution Loop                │
│  └─ Video Recording                     │
├─────────────────────────────────────────┤
│         Monitoring Layer                │
│  ├─ dashboard.py (Real-time UI)        │
│  ├─ monitor.py (Metrics Collection)     │
│  └─ health_check.py (Validation)        │
├─────────────────────────────────────────┤
│       Process Management Layer          │
│  ├─ process_manager.py (Lifecycle)      │
│  └─ auto_recovery.py (Self-healing)     │
├─────────────────────────────────────────┤
│         Infrastructure                  │
│  ├─ Conda Environment (steve1)          │
│  ├─ PyTorch + CUDA                      │
│  ├─ MineCLIP + x-transformers==0.27.1   │
│  └─ MineRL + Java 8                     │
└─────────────────────────────────────────┘
```

### File Structure

```
STEVE-1/
├── deploy/
│   ├── config/
│   │   └── production.yaml          # Production configuration
│   ├── launcher.py                  # Agent launcher
│   ├── monitor.py                   # System monitoring
│   ├── health_check.py              # Health validation
│   ├── dashboard.py                 # Real-time dashboard
│   ├── process_manager.py           # Process management
│   ├── auto_recovery.py             # Auto-recovery system
│   ├── production_deploy.sh         # Full deployment script
│   └── quick_start.sh               # Quick launch script
├── requirements.txt                 # Python dependencies
├── environment.yml                  # Conda environment spec
├── logs/                            # Execution logs
├── videos/                          # Generated videos
└── data/weights/                    # Model weights
```

---

## Support & Resources

### Documentation

- **STEVE-1 Paper:** [arXiv](https://arxiv.org/abs/2306.00937)
- **GitHub Repository:** [STEVE-1](https://github.com/Shalev-Lifshitz/STEVE-1)
- **MineRL Docs:** [minerl.io](https://minerl.io)

### Common Commands Quick Reference

```bash
# Deployment
./deploy/production_deploy.sh              # Full deployment
./deploy/quick_start.sh "prompt"           # Quick run

# Running agents
python deploy/launcher.py --prompt "..."   # Single agent
python deploy/launcher.py --batch file.txt # Batch mode

# Monitoring
python deploy/dashboard.py                 # Interactive dashboard
python deploy/monitor.py --watch           # System monitor
python deploy/health_check.py              # Health check

# Process management
python deploy/process_manager.py list      # List processes
python deploy/process_manager.py monitor   # Auto-restart

# Recovery
python deploy/auto_recovery.py             # Auto-recovery daemon

# Troubleshooting
nvidia-smi                                 # GPU status
conda list                                 # Installed packages
tail -f logs/launcher_*.log                # Live logs
```

---

## Changelog

**2025-11-07:**
- Initial production deployment infrastructure
- Added comprehensive monitoring and auto-recovery
- Documented x-transformers==0.27.1 fix
- Created automated deployment scripts

---

**For issues or questions, check logs first:**
```bash
ls -lt logs/ | head -10  # Recent logs
tail -100 logs/deployment_*.log  # Latest deployment
```
