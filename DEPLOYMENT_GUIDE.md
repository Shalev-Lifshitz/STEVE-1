# STEVE-1 Production Deployment Guide

**Version**: 1.0
**Last Updated**: 2025-11-07
**Status**: Production Ready

---

## Quick Start

### Launch Single Agent

```bash
cd /home/neo/STEVE-1
./start_minecraft_builder.sh --prompt "build a house"
```

### Launch Multi-Agent Team

```bash
./deploy/multi_agent.sh --agents 3 --task "build a village"
```

### Run Test Suite

```bash
./deploy/test_suite.py --difficulty all
```

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Configuration](#configuration)
3. [Deployment Modes](#deployment-modes)
4. [Monitoring](#monitoring)
5. [Troubleshooting](#troubleshooting)
6. [Performance Tuning](#performance-tuning)
7. [Maintenance](#maintenance)

---

## Prerequisites

### System Requirements

- **GPU**: NVIDIA GPU with 8GB+ VRAM (12GB recommended)
  - RTX 5070 (12GB) - Fully supported
  - RTX 3080/4080/4090 - Supported
  - RTX 3060/3070 - Supported (limited concurrent agents)

- **RAM**: 16GB minimum, 32GB recommended

- **Storage**: 20GB free space
  - 3.5GB for model weights
  - Additional space for recordings and logs

- **OS**: Linux (Ubuntu 20.04+, WSL2)

### Software Requirements

- **Python**: 3.10+ (managed via conda)
- **PyTorch**: 2.0+ with CUDA support
- **Java**: OpenJDK 8 JDK (for Minecraft/Malmo)
- **Conda**: Miniconda3 or Anaconda

### Environment Setup

```bash
# Activate conda environment
source ~/miniconda3/bin/activate steve1

# Verify Java 8
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
java -version  # Should show 1.8.x

# Verify CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Configuration

### Production Configuration File

Location: `deploy/config/production.yaml`

**Key Settings:**

```yaml
# GPU Settings
resources:
  max_agents_concurrent: 4      # Adjust based on VRAM
  agent_memory_per_instance: 2.5GB

# Agent Behavior
agent:
  text_cond_scale: 6.0          # Prompt conditioning strength
  gameplay_length: 1000         # Steps per episode

# Recording
recording:
  enabled: true
  output_dir: data/recordings
  resolution: [128, 128]
```

### Environment Variables

Required environment variables (set automatically by launcher scripts):

```bash
JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
CUDA_VISIBLE_DEVICES=0
# DISPLAY unset for headless operation
```

---

## Deployment Modes

### 1. Single Agent Mode

**Use Case**: Testing, specific tasks, development

```bash
./start_minecraft_builder.sh --prompt "mine diamonds"
```

**Features**:
- Simple one-command deployment
- Automatic health checks
- Video recording
- Full logging

**Output**:
- Video: `data/recordings/agent_TIMESTAMP_prompt.mp4`
- Logs: `logs/steve1_production.log`
- Status: `logs/agent_status.json`

### 2. Batch Mode

**Use Case**: Multiple sequential tasks

**Create prompts file** (`prompts.txt`):
```
walk forward
chop tree
build shelter
mine stone
```

**Run batch**:
```bash
./start_minecraft_builder.sh --batch prompts.txt
```

### 3. Multi-Agent Mode

**Use Case**: Coordinated building, parallel tasks

```bash
./deploy/multi_agent.sh --agents 3 --task "build a village"
```

**Configuration**:
- `--agents N`: Number of agents (max 4 for 12GB GPU)
- `--task TEXT`: Shared task description

**Each agent receives**: `"build a village (agent 1 of 3)"`

**Resource Usage**:
| Agents | VRAM | Recommended GPU |
|--------|------|-----------------|
| 1      | 2.5GB | 8GB+ |
| 2      | 5GB   | 8GB+ |
| 3      | 7.5GB | 12GB+ |
| 4      | 10GB  | 12GB+ |

---

## Monitoring

### Real-Time Monitoring

```bash
./deploy/monitor.py --watch --interval 5
```

**Displays**:
- CPU/RAM usage
- GPU memory and utilization
- GPU temperature
- Active agent status

### One-Time Status Check

```bash
./deploy/monitor.py
```

### Generate Performance Report

```bash
./deploy/monitor.py --report 20251107
```

### Log Files

| File | Purpose |
|------|---------|
| `logs/steve1_production.log` | Main application log |
| `logs/agent_status.json` | Current agent status |
| `logs/metrics/system_YYYYMMDD.jsonl` | System metrics (time-series) |
| `logs/multi_agent/agent_N.log` | Per-agent logs (multi-agent mode) |

---

## Troubleshooting

### Health Check Failed

**Run diagnostics**:
```bash
./deploy/health_check.py
```

**Common Issues**:

1. **CUDA not available**
   - Verify: `nvidia-smi`
   - Check PyTorch: `python -c "import torch; print(torch.cuda.is_available())"`

2. **Java not found**
   ```bash
   export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
   export PATH=$JAVA_HOME/bin:$PATH
   ```

3. **Model weights missing**
   - Check: `ls -lh data/weights/*/*.{model,weights,pt,pth}`
   - All files should exist and be >1MB

4. **MineCLIP loading fails**
   - Verify GPU memory available: `nvidia-smi`
   - Check CUDA compatibility

### Environment Hangs on First Run

**Cause**: Minecraft/Malmo compiling (first run only)

**Solution**: Wait 2-5 minutes for compilation to complete

**Verify compilation succeeded**:
```bash
ls ~/.minedojo/*/build/libs/*.jar
```

### Out of Memory

**Symptoms**: CUDA out of memory error

**Solutions**:
1. Reduce concurrent agents
2. Reduce `gameplay_length` in config
3. Close other GPU applications
4. Use smaller resolution in config

### Agent Produces No Output

**Debugging**:
1. Check logs: `tail -f logs/steve1_production.log`
2. Verify environment initialized: Look for "Environment reset" in logs
3. Check video was created: `ls -lh data/recordings/`

### Slow Performance

**Run benchmark**:
```bash
./deploy/benchmark.py
```

**Expected performance** (RTX 5070):
- FPS: 25-35
- Step time: 30-40ms
- Startup time: 10-15s

**If slower**:
- Check GPU utilization: `nvidia-smi`
- Close background applications
- Verify no CPU throttling

---

## Performance Tuning

### GPU Optimization

**For RTX 5070 (12GB)**:
```yaml
resources:
  max_agents_concurrent: 4
  agent_memory_per_instance: 2.5GB
```

**For RTX 3060 (12GB)**:
```yaml
resources:
  max_agents_concurrent: 3
  agent_memory_per_instance: 3.5GB
```

**For RTX 4090 (24GB)**:
```yaml
resources:
  max_agents_concurrent: 8
  agent_memory_per_instance: 2.5GB
```

### Java Heap Settings

**Default** (sufficient for most cases):
```yaml
resources:
  java_heap_min: 1G
  java_heap_max: 3G
```

**For multiple agents**:
```yaml
resources:
  java_heap_min: 2G
  java_heap_max: 4G
```

### Video Recording

**Disable for maximum performance**:
```yaml
recording:
  enabled: false
```

**Reduce resolution**:
```yaml
recording:
  resolution: [64, 64]  # Lower quality, faster encoding
```

---

## Maintenance

### Daily Maintenance

**Check disk space**:
```bash
df -h .
```

**Clear old recordings** (keep last 7 days):
```bash
find data/recordings -name "*.mp4" -mtime +7 -delete
```

**Rotate logs** (keep last 30 days):
```bash
find logs -name "*.log" -mtime +30 -delete
```

### Weekly Maintenance

**Review performance metrics**:
```bash
./deploy/monitor.py --report $(date +%Y%m%d)
```

**Run test suite**:
```bash
./deploy/test_suite.py --difficulty easy
```

**Check GPU health**:
```bash
nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu --format=csv
```

### Monthly Maintenance

**Update dependencies** (if needed):
```bash
conda activate steve1
conda update --all
```

**Backup configurations**:
```bash
tar -czf backup_$(date +%Y%m%d).tar.gz deploy/config/ logs/
```

**Full test suite**:
```bash
./deploy/test_suite.py --difficulty all
```

### Backup Strategy

**Critical files to backup**:
- `deploy/config/production.yaml` - Configuration
- `data/weights/` - Model weights (3.5GB)
- `logs/agent_status.json` - Current state
- Important recordings from `data/recordings/`

**Backup command**:
```bash
tar -czf steve1_backup_$(date +%Y%m%d).tar.gz \
  deploy/config/ \
  logs/ \
  data/recordings/*.mp4
```

---

## Advanced Usage

### Custom Configuration

```bash
# Copy default config
cp deploy/config/production.yaml deploy/config/custom.yaml

# Edit settings
nano deploy/config/custom.yaml

# Use custom config
./deploy/launcher.py --config deploy/config/custom.yaml --prompt "test"
```

### Programmatic Usage

```python
from deploy.launcher import ProductionLauncher

# Initialize
launcher = ProductionLauncher(config_path="deploy/config/production.yaml")

# Launch agent
status = launcher.launch_single_agent(
    prompt="build a house",
    agent_id="custom_agent"
)

# Check result
if status.status == "completed":
    print(f"Video: {status.video_path}")
```

### Batch Processing with Python

```python
from deploy.launcher import ProductionLauncher

prompts = [
    "walk forward",
    "chop tree",
    "build shelter"
]

launcher = ProductionLauncher()
launcher.launch_batch(prompts, sequential=True)
```

---

## Benchmarking

### Run Full Benchmark

```bash
./deploy/benchmark.py --output benchmark_results.json
```

### Quick Performance Check

```bash
./deploy/benchmark.py --steps 100
```

**Expected results** (RTX 5070):
- Model loading: 10-15s
- Inference FPS: 25-35
- GPU memory: 2.5GB peak
- Step time: 30-40ms

---

## Support

### Getting Help

1. Check logs: `cat logs/steve1_production.log`
2. Run health check: `./deploy/health_check.py`
3. Review this guide's troubleshooting section
4. Check GPU status: `nvidia-smi`

### Reporting Issues

Include:
- Output of `./deploy/health_check.py`
- Relevant logs from `logs/`
- GPU info: `nvidia-smi`
- Command that failed

---

## Appendix

### Directory Structure

```
STEVE-1/
├── deploy/
│   ├── config/
│   │   └── production.yaml      # Main configuration
│   ├── launcher.py               # Agent launcher
│   ├── monitor.py                # Monitoring system
│   ├── health_check.py           # Health checks
│   ├── test_suite.py             # Test suite
│   ├── benchmark.py              # Performance benchmarks
│   └── multi_agent.sh            # Multi-agent orchestration
├── data/
│   ├── weights/                  # Model weights (3.5GB)
│   └── recordings/               # Video recordings
├── logs/
│   ├── steve1_production.log     # Main log
│   ├── agent_status.json         # Agent status
│   └── metrics/                  # Performance metrics
├── start_minecraft_builder.sh    # Main entry point
└── DEPLOYMENT_GUIDE.md           # This file
```

### Quick Reference Commands

```bash
# Single agent
./start_minecraft_builder.sh --prompt "build a house"

# Multi-agent
./deploy/multi_agent.sh --agents 3 --task "build village"

# Monitor
./deploy/monitor.py --watch

# Health check
./deploy/health_check.py

# Test suite
./deploy/test_suite.py --difficulty easy

# Benchmark
./deploy/benchmark.py
```

---

**End of Deployment Guide**
