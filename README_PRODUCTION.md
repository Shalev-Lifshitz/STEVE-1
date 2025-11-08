# STEVE-1 Production Deployment System

**Production-ready infrastructure for deploying STEVE-1 Minecraft AI agents at scale.**

---

## Overview

This deployment system provides enterprise-grade infrastructure for running STEVE-1 agents in production, including:

- **One-command deployment** - Launch agents with a single command
- **Multi-agent orchestration** - Coordinate multiple agents on shared tasks
- **Real-time monitoring** - Track GPU, CPU, memory, and agent performance
- **Automated health checks** - Validate environment before deployment
- **Comprehensive testing** - Test suite with easy/medium/hard tasks
- **Performance benchmarking** - Measure and optimize agent performance
- **Graceful failure handling** - Auto-restart, error recovery, cleanup

---

## Quick Start

### 1. Single Agent

```bash
cd /home/neo/STEVE-1
./start_minecraft_builder.sh --prompt "build a house"
```

**Output**: Video recording in `data/recordings/`

### 2. Multi-Agent Team

```bash
./deploy/multi_agent.sh --agents 3 --task "build a village"
```

**Output**: Multiple agents working in parallel

### 3. Run Tests

```bash
./deploy/test_suite.py --difficulty easy
```

**Output**: Test results and videos

---

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│           start_minecraft_builder.sh                │
│              (Main Entry Point)                     │
└─────────────┬───────────────────────────────────────┘
              │
              ├──> health_check.py (Pre-flight validation)
              │
              ├──> launcher.py (Agent lifecycle management)
              │     │
              │     ├──> MineCLIP (Text encoding)
              │     ├──> VPT Agent (Policy network)
              │     └──> MineDojo Env (Minecraft simulation)
              │
              └──> monitor.py (Real-time monitoring)

Multi-Agent:
┌─────────────────────────────────────────────────────┐
│              multi_agent.sh                         │
│          (Parallel orchestration)                   │
└─────────┬──────────────────────────────────────────┘
          │
          ├──> launcher.py (Agent 1)
          ├──> launcher.py (Agent 2)
          └──> launcher.py (Agent N)
```

---

## Infrastructure Components

### 1. Main Launcher (`start_minecraft_builder.sh`)

**Purpose**: Primary deployment entry point

**Features**:
- Environment validation
- Automatic health checks
- Java/CUDA configuration
- Headless operation
- Error handling

**Usage**:
```bash
./start_minecraft_builder.sh --prompt "mine diamonds"
./start_minecraft_builder.sh --batch prompts.txt
./start_minecraft_builder.sh --prompt "test" --skip-health
```

### 2. Agent Launcher (`deploy/launcher.py`)

**Purpose**: Manages agent lifecycle and execution

**Features**:
- Model loading and caching
- Environment management
- Video recording
- Status tracking
- Graceful shutdown
- Auto-restart on failure

**Usage**:
```bash
python deploy/launcher.py --prompt "build house"
python deploy/launcher.py --batch tasks.txt
python deploy/launcher.py --prompt "test" --agent-id custom_agent
```

**API**:
```python
from deploy.launcher import ProductionLauncher

launcher = ProductionLauncher()
status = launcher.launch_single_agent(prompt="build house")

# Check result
print(f"Status: {status.status}")
print(f"Video: {status.video_path}")
```

### 3. Health Check System (`deploy/health_check.py`)

**Purpose**: Pre-flight validation of system readiness

**Checks**:
- Python version (3.10+)
- PyTorch version (2.0+)
- CUDA availability
- GPU memory (8GB+)
- Java 8 JDK
- Model weights (all present)
- Disk space (10GB+)
- STEVE-1 module import
- MineCLIP loading

**Usage**:
```bash
./deploy/health_check.py
# Exit code 0 = all critical checks pass
# Exit code 1 = critical failures
```

### 4. Monitoring System (`deploy/monitor.py`)

**Purpose**: Real-time system and agent monitoring

**Metrics**:
- CPU usage
- RAM usage
- GPU memory
- GPU utilization
- GPU temperature
- Agent status
- FPS and performance

**Usage**:
```bash
# One-time check
./deploy/monitor.py

# Continuous monitoring
./deploy/monitor.py --watch --interval 5

# Generate report
./deploy/monitor.py --report 20251107
```

### 5. Multi-Agent Orchestration (`deploy/multi_agent.sh`)

**Purpose**: Deploy multiple coordinated agents

**Features**:
- Parallel agent execution
- Resource-aware scheduling
- Staggered launches
- Unified monitoring
- Graceful cleanup

**Usage**:
```bash
./deploy/multi_agent.sh --agents 3 --task "build village"
```

**Resource Limits**:
- RTX 5070 (12GB): Max 4 agents
- RTX 3060 (12GB): Max 3 agents
- RTX 4090 (24GB): Max 8 agents

### 6. Test Suite (`deploy/test_suite.py`)

**Purpose**: Comprehensive agent capability testing

**Test Levels**:
- **Easy** (3 tests, 5 min): Basic movement, camera, jump
- **Medium** (3 tests, 15 min): Chopping, crafting, collecting
- **Hard** (3 tests, 60 min): Building, tools, mining

**Usage**:
```bash
# Run specific level
./deploy/test_suite.py --difficulty easy

# Run all tests
./deploy/test_suite.py --difficulty all

# Custom output directory
./deploy/test_suite.py --difficulty medium --output-dir results/
```

**Output**:
- JSON results file
- Video recordings for each test
- Pass/fail summary
- Performance metrics

### 7. Performance Benchmark (`deploy/benchmark.py`)

**Purpose**: Measure system performance

**Benchmarks**:
- Model loading time
- Text encoding time
- Agent inference FPS
- GPU memory usage
- Step time latency

**Usage**:
```bash
# Full benchmark
./deploy/benchmark.py

# Save results
./deploy/benchmark.py --output benchmark.json

# Quick benchmark
./deploy/benchmark.py --steps 100
```

**Expected Performance** (RTX 5070):
```
Model Loading:
  MineCLIP:    3-5s
  Prior:       1-2s
  Agent:       2-3s
  Total:       10-15s

Inference:
  FPS:         25-35
  Step time:   30-40ms
  GPU memory:  2.5GB
```

---

## Configuration

### Production Config (`deploy/config/production.yaml`)

**Key sections**:

```yaml
# Environment
environment:
  java_home: /usr/lib/jvm/java-8-openjdk-amd64
  cuda_visible_devices: "0"

# Models
models:
  vpt_model: data/weights/vpt/2x.model
  steve1_weights: data/weights/steve1/steve1.weights
  # ... more

# Agent settings
agent:
  text_cond_scale: 6.0
  gameplay_length: 1000

# Resources
resources:
  max_agents_concurrent: 4
  agent_memory_per_instance: 2.5GB

# Recording
recording:
  enabled: true
  output_dir: data/recordings
  resolution: [128, 128]

# Logging
logging:
  level: INFO
  file: logs/steve1_production.log
```

**Customization**:
```bash
# Copy default config
cp deploy/config/production.yaml deploy/config/custom.yaml

# Edit
nano deploy/config/custom.yaml

# Use
python deploy/launcher.py --config deploy/config/custom.yaml --prompt "test"
```

---

## Operational Workflows

### Development Workflow

```bash
# 1. Validate environment
./deploy/health_check.py

# 2. Run quick test
./start_minecraft_builder.sh --prompt "walk forward"

# 3. Run test suite
./deploy/test_suite.py --difficulty easy

# 4. Benchmark performance
./deploy/benchmark.py
```

### Production Workflow

```bash
# 1. Health check
./deploy/health_check.py

# 2. Start monitoring (separate terminal)
./deploy/monitor.py --watch --interval 10

# 3. Deploy agent(s)
./start_minecraft_builder.sh --prompt "build structure"

# 4. Review results
ls -lh data/recordings/
cat logs/agent_status.json
```

### Batch Processing

```bash
# 1. Create prompts file
cat > prompts.txt <<EOF
walk forward
chop tree
build shelter
mine stone
craft tools
EOF

# 2. Run batch
./start_minecraft_builder.sh --batch prompts.txt

# 3. Monitor progress
tail -f logs/steve1_production.log
```

---

## Monitoring and Observability

### Real-Time Monitoring

```bash
# Terminal 1: Agent deployment
./start_minecraft_builder.sh --prompt "build house"

# Terminal 2: System monitoring
./deploy/monitor.py --watch --interval 5

# Terminal 3: Log monitoring
tail -f logs/steve1_production.log
```

### Metrics Collection

**System metrics** (auto-collected):
- Saved to: `logs/metrics/system_YYYYMMDD.jsonl`
- Format: JSON lines (one per measurement)
- Retention: Configurable (default 30 days)

**Agent status** (real-time):
- Saved to: `logs/agent_status.json`
- Updated continuously during execution
- Contains: status, steps, timing, errors

### Performance Reporting

```bash
# Daily report
./deploy/monitor.py --report $(date +%Y%m%d)

# Weekly analysis
for d in $(seq 0 6); do
  date -d "$d days ago" +%Y%m%d
done | while read date; do
  ./deploy/monitor.py --report $date 2>/dev/null
done
```

---

## Troubleshooting

### Common Issues

**1. Health check fails**
```bash
# Run diagnostics
./deploy/health_check.py

# Fix Java
export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64

# Fix CUDA
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

**2. Out of memory**
```bash
# Check GPU usage
nvidia-smi

# Reduce concurrent agents
nano deploy/config/production.yaml
# Set max_agents_concurrent to lower value
```

**3. Slow performance**
```bash
# Run benchmark
./deploy/benchmark.py

# Check GPU utilization
nvidia-smi dmon -s u

# Disable recording if needed
nano deploy/config/production.yaml
# Set recording.enabled to false
```

**4. Agent hangs on first run**
- **Cause**: Minecraft compilation (first run only)
- **Solution**: Wait 2-5 minutes
- **Verify**: `ls ~/.minedojo/*/build/libs/*.jar`

### Debug Mode

```bash
# Enable debug logging
export STEVE1_LOG_LEVEL=DEBUG

# Run with verbose output
python deploy/launcher.py --prompt "test" 2>&1 | tee debug.log
```

---

## Performance Optimization

### GPU Tuning

**RTX 5070 (12GB) - Recommended**:
```yaml
resources:
  max_agents_concurrent: 4
  agent_memory_per_instance: 2.5GB
```

**RTX 3060 (12GB) - Conservative**:
```yaml
resources:
  max_agents_concurrent: 3
  agent_memory_per_instance: 3.5GB
```

**RTX 4090 (24GB) - Aggressive**:
```yaml
resources:
  max_agents_concurrent: 8
  agent_memory_per_instance: 2.5GB
```

### Recording Optimization

**Disable for max speed**:
```yaml
recording:
  enabled: false
```

**Reduce resolution**:
```yaml
recording:
  resolution: [64, 64]  # Faster encoding
```

### Java Heap Tuning

**Single agent**:
```yaml
resources:
  java_heap_min: 1G
  java_heap_max: 3G
```

**Multi-agent**:
```yaml
resources:
  java_heap_min: 2G
  java_heap_max: 4G
```

---

## Maintenance

### Daily
```bash
# Health check
./deploy/health_check.py

# Clear old recordings (>7 days)
find data/recordings -mtime +7 -delete
```

### Weekly
```bash
# Test suite
./deploy/test_suite.py --difficulty easy

# Performance report
./deploy/monitor.py --report $(date -d "1 week ago" +%Y%m%d)
```

### Monthly
```bash
# Full test suite
./deploy/test_suite.py --difficulty all

# Benchmark
./deploy/benchmark.py --output monthly_benchmark.json

# Backup
tar -czf backup_$(date +%Y%m%d).tar.gz deploy/config/ logs/
```

---

## File Structure

```
STEVE-1/
├── start_minecraft_builder.sh        # Main entry point
├── deploy/
│   ├── config/
│   │   └── production.yaml           # Configuration
│   ├── launcher.py                   # Agent launcher
│   ├── monitor.py                    # Monitoring
│   ├── health_check.py               # Health checks
│   ├── test_suite.py                 # Testing
│   ├── benchmark.py                  # Benchmarking
│   └── multi_agent.sh                # Multi-agent
├── data/
│   ├── weights/                      # Model weights
│   └── recordings/                   # Videos
├── logs/
│   ├── steve1_production.log         # Main log
│   ├── agent_status.json             # Status
│   └── metrics/                      # Metrics
├── DEPLOYMENT_GUIDE.md               # Full guide
├── OPERATIONS_RUNBOOK.md             # Operations
└── README_PRODUCTION.md              # This file
```

---

## API Reference

### ProductionLauncher

```python
from deploy.launcher import ProductionLauncher

# Initialize
launcher = ProductionLauncher(
    config_path="deploy/config/production.yaml"
)

# Launch single agent
status = launcher.launch_single_agent(
    prompt="build a house",
    agent_id="agent_001"
)

# Launch batch
prompts = ["walk", "jump", "mine"]
launcher.launch_batch(prompts, sequential=True)

# Get status
print(status.status)        # "completed", "failed", etc.
print(status.video_path)    # Path to recording
print(status.error)         # Error message if failed
```

### ProductionMonitor

```python
from deploy.monitor import ProductionMonitor

# Initialize
monitor = ProductionMonitor(metrics_dir="logs/metrics")

# Collect metrics
metrics = monitor.collect_system_metrics()

print(f"GPU: {metrics.gpu_memory_used_gb:.1f}GB")
print(f"FPS: {metrics.gpu_utilization}%")

# Watch continuously
monitor.watch(interval_seconds=5)

# Generate report
monitor.generate_report(date="20251107")
```

### HealthChecker

```python
from deploy.health_check import HealthChecker

checker = HealthChecker()
ready = checker.run_all_checks()

if ready:
    print("System ready for deployment")
else:
    print("Health check failed")
    # Review checker.results for details
```

---

## Support

### Documentation
- **Deployment Guide**: `DEPLOYMENT_GUIDE.md` - Full deployment documentation
- **Operations Runbook**: `OPERATIONS_RUNBOOK.md` - Day-to-day operations
- **This README**: Quick reference and API docs

### Getting Help

1. Run health check: `./deploy/health_check.py`
2. Check logs: `cat logs/steve1_production.log`
3. Review troubleshooting section above
4. Check GPU: `nvidia-smi`

### Reporting Issues

Include:
- Output of `./deploy/health_check.py`
- Relevant logs from `logs/`
- GPU info: `nvidia-smi`
- Command that failed
- Configuration file used

---

## License

MIT License - See main STEVE-1 repository

---

## Credits

**STEVE-1**: https://github.com/Shalev-Lifshitz/STEVE-1
**MineDojo**: https://github.com/MineDojo/MineDojo
**VPT**: OpenAI Video Pre-Training

---

**Production Deployment System v1.0**
**Status**: Production Ready
**Last Updated**: 2025-11-07
