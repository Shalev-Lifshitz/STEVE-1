# STEVE-1 Production Deployment - File Index

**Complete index of all deployment files and documentation**

---

## Quick Access

**Main Entry Point**: `/home/neo/STEVE-1/start_minecraft_builder.sh`

**Key Commands**:
```bash
./start_minecraft_builder.sh --prompt "TEXT"    # Deploy single agent
./deploy/multi_agent.sh --agents N --task "TEXT" # Deploy team
./deploy/health_check.py                        # Validate system
./deploy/monitor.py --watch                     # Monitor execution
./verify_deployment.sh                          # Verify installation
```

---

## Deployment Scripts

### Main Launcher
- **`start_minecraft_builder.sh`** (100 lines)
  - Primary deployment entry point
  - Automatic environment setup
  - Health check integration
  - Error handling and logging

### Verification
- **`verify_deployment.sh`** (150 lines)
  - Automated deployment verification
  - File structure validation
  - Model weights checking
  - Permission verification

### Agent Management
- **`deploy/launcher.py`** (450 lines)
  - Production agent launcher
  - Single and batch modes
  - Model loading and caching
  - Status tracking
  - Video recording
  - Graceful shutdown
  - Auto-restart capability

### Multi-Agent Orchestration
- **`deploy/multi_agent.sh`** (100 lines)
  - Parallel agent coordination
  - Resource-aware scheduling
  - Staggered launches
  - Unified monitoring
  - Graceful cleanup

---

## Monitoring and Health

### Real-Time Monitoring
- **`deploy/monitor.py`** (350 lines)
  - System resource monitoring
  - GPU metrics (memory, utilization, temperature)
  - Agent status tracking
  - Time-series logging
  - Performance reports
  - Continuous watch mode

### Health Validation
- **`deploy/health_check.py`** (300 lines)
  - Pre-flight system validation
  - Python/PyTorch version checks
  - CUDA availability
  - GPU memory verification
  - Java 8 JDK validation
  - Model weights verification
  - MineCLIP loading test
  - Disk space check

---

## Testing and Benchmarking

### Test Suite
- **`deploy/test_suite.py`** (400 lines)
  - Automated testing framework
  - 9 test cases across 3 difficulty levels
  - Easy: Movement, camera, jump (5 min)
  - Medium: Chopping, crafting, collecting (15 min)
  - Hard: Building, tools, mining (60 min)
  - Video recording validation
  - Performance metrics
  - Automated pass/fail

### Performance Benchmarking
- **`deploy/benchmark.py`** (350 lines)
  - Model loading benchmarks
  - Inference FPS measurement
  - GPU memory profiling
  - Step latency analysis
  - Comprehensive reporting

---

## Configuration

### Production Configuration
- **`deploy/config/production.yaml`** (150 lines)
  - Environment settings
  - Model file paths
  - Agent parameters
  - Resource limits
  - Recording configuration
  - Logging setup
  - Monitoring configuration
  - Multi-agent settings
  - Performance tuning

---

## Documentation

### System Overview
- **`README_PRODUCTION.md`** (~15 pages)
  - Architecture overview
  - System capabilities
  - Quick start guide
  - API reference
  - Usage examples
  - File structure
  - Support resources

### Deployment Guide
- **`DEPLOYMENT_GUIDE.md`** (~18 pages)
  - Prerequisites and requirements
  - Configuration management
  - Deployment modes (single, batch, multi-agent)
  - Monitoring and observability
  - Troubleshooting guide
  - Performance tuning
  - Maintenance procedures
  - Advanced usage

### Operations Manual
- **`OPERATIONS_RUNBOOK.md`** (~20 pages)
  - Daily operations checklist
  - Common procedures
  - Incident response
  - Emergency procedures
  - Monitoring and alerting
  - Maintenance schedules
  - Troubleshooting flowcharts
  - Contact and escalation

### Status Documents
- **`PRODUCTION_READY.md`** (~12 pages)
  - System status overview
  - Deployment capabilities
  - Performance benchmarks
  - Configuration details
  - Maintenance schedule
  - Success criteria
  - Next steps

- **`DEPLOYMENT_COMPLETE.md`** (~10 pages)
  - Executive summary
  - Deliverables overview
  - Technical specifications
  - Operational workflows
  - Known limitations
  - Usage examples

- **`DEPLOYMENT_SUMMARY.txt`**
  - Visual ASCII summary
  - Quick reference
  - Command examples
  - Status dashboard

- **`DEPLOYMENT_INDEX.md`** (This file)
  - Complete file listing
  - Purpose descriptions
  - Quick navigation

---

## Data and Weights

### Model Weights (3.5GB total)
Location: `data/weights/`

- **VPT**:
  - `data/weights/vpt/2x.model` (4KB)
  - `data/weights/vpt/rl-from-foundation-2x.weights` (948MB)

- **STEVE-1**:
  - `data/weights/steve1/steve1.weights` (952MB)
  - `data/weights/steve1/steve1_prior.pt` (9.1MB)

- **MineCLIP**:
  - `data/weights/mineclip/attn.pth` (605MB)

### Output Directories
- **`data/recordings/`** - Video recordings (MP4)
- **`logs/`** - Log files and metrics
- **`logs/metrics/`** - Time-series metrics (JSON lines)
- **`logs/multi_agent/`** - Per-agent logs (multi-agent mode)

---

## Log Files

### Application Logs
- **`logs/steve1_production.log`**
  - Main application log
  - All agent activities
  - Errors and warnings
  - Performance data

### Status Files
- **`logs/agent_status.json`**
  - Real-time agent status
  - Progress tracking
  - Completion status
  - Error messages

### Metrics
- **`logs/metrics/system_YYYYMMDD.jsonl`**
  - Time-series system metrics
  - CPU/RAM/GPU usage
  - Temperature data
  - Agent performance

---

## Directory Structure

```
STEVE-1/
├── Deployment Scripts
│   ├── start_minecraft_builder.sh       # Main entry point
│   ├── verify_deployment.sh             # Verification
│   └── deploy/
│       ├── launcher.py                  # Agent launcher
│       ├── monitor.py                   # Monitoring
│       ├── health_check.py              # Health checks
│       ├── test_suite.py                # Testing
│       ├── benchmark.py                 # Benchmarking
│       ├── multi_agent.sh               # Multi-agent
│       └── config/
│           └── production.yaml          # Configuration
│
├── Documentation
│   ├── README_PRODUCTION.md             # System overview
│   ├── DEPLOYMENT_GUIDE.md              # Full guide
│   ├── OPERATIONS_RUNBOOK.md            # Operations
│   ├── PRODUCTION_READY.md              # Status
│   ├── DEPLOYMENT_COMPLETE.md           # Summary
│   ├── DEPLOYMENT_SUMMARY.txt           # Visual summary
│   └── DEPLOYMENT_INDEX.md              # This file
│
├── Data
│   ├── weights/                         # Model weights (3.5GB)
│   │   ├── vpt/
│   │   ├── steve1/
│   │   └── mineclip/
│   └── recordings/                      # Video outputs
│
└── Logs
    ├── steve1_production.log            # Main log
    ├── agent_status.json                # Status
    ├── metrics/                         # Time-series
    └── multi_agent/                     # Per-agent logs
```

---

## Code Statistics

### Total Lines
- **Total deployment code**: 2,095 lines
- **Total documentation**: 75+ pages

### By Component
- Deployment scripts: ~1,700 lines Python
- Shell scripts: ~350 lines Bash
- Configuration: ~150 lines YAML
- Documentation: ~75 pages Markdown

### By Purpose
- Infrastructure: ~650 lines
- Monitoring: ~350 lines
- Testing: ~750 lines
- Configuration: ~150 lines
- Documentation: ~200 lines

---

## Quick Reference

### Common Files
```bash
# Main launcher
./start_minecraft_builder.sh

# Verification
./verify_deployment.sh

# Health check
./deploy/health_check.py

# Monitoring
./deploy/monitor.py

# Testing
./deploy/test_suite.py

# Benchmarking
./deploy/benchmark.py

# Multi-agent
./deploy/multi_agent.sh

# Configuration
deploy/config/production.yaml

# Main log
logs/steve1_production.log
```

### Documentation
```bash
# System overview
README_PRODUCTION.md

# Complete guide
DEPLOYMENT_GUIDE.md

# Operations manual
OPERATIONS_RUNBOOK.md

# Status and summary
PRODUCTION_READY.md
DEPLOYMENT_COMPLETE.md

# Visual summary
DEPLOYMENT_SUMMARY.txt

# This index
DEPLOYMENT_INDEX.md
```

---

## File Purposes

### Scripts by Purpose

**Deployment**:
- `start_minecraft_builder.sh` - Main deployment
- `deploy/launcher.py` - Agent lifecycle
- `deploy/multi_agent.sh` - Multi-agent orchestration

**Validation**:
- `verify_deployment.sh` - Installation verification
- `deploy/health_check.py` - System health validation

**Operations**:
- `deploy/monitor.py` - Real-time monitoring
- `deploy/test_suite.py` - Automated testing
- `deploy/benchmark.py` - Performance measurement

**Configuration**:
- `deploy/config/production.yaml` - Production settings

---

## Navigation Guide

### For First-Time Users
1. Read: `README_PRODUCTION.md`
2. Run: `./verify_deployment.sh`
3. Run: `./deploy/health_check.py`
4. Read: Quick start section in `DEPLOYMENT_GUIDE.md`
5. Try: `./start_minecraft_builder.sh --prompt "walk forward"`

### For Operators
1. Reference: `OPERATIONS_RUNBOOK.md`
2. Daily: Run health check, monitor logs
3. Issues: Troubleshooting section in `DEPLOYMENT_GUIDE.md`

### For Developers
1. Code: `deploy/launcher.py` - Core implementation
2. API: API reference in `README_PRODUCTION.md`
3. Config: `deploy/config/production.yaml`

---

## Related Files

### Original STEVE-1 Files
- `steve1/` - Original STEVE-1 code
- `data/weights/` - Model weights
- `README.md` - Original README
- `QUICKSTART.md` - Original quick start

### Supporting Files
- `pyproject.toml` - Python dependencies
- `.gitignore` - Git exclusions
- Various test and debug files

---

## File Locations (Absolute Paths)

All files under: `/home/neo/STEVE-1/`

**Main Scripts**:
- `/home/neo/STEVE-1/start_minecraft_builder.sh`
- `/home/neo/STEVE-1/verify_deployment.sh`
- `/home/neo/STEVE-1/deploy/launcher.py`
- `/home/neo/STEVE-1/deploy/monitor.py`
- `/home/neo/STEVE-1/deploy/health_check.py`

**Documentation**:
- `/home/neo/STEVE-1/README_PRODUCTION.md`
- `/home/neo/STEVE-1/DEPLOYMENT_GUIDE.md`
- `/home/neo/STEVE-1/OPERATIONS_RUNBOOK.md`

**Configuration**:
- `/home/neo/STEVE-1/deploy/config/production.yaml`

---

## Version Information

- **Deployment System**: v1.0
- **Date**: 2025-11-07
- **Status**: Production Ready
- **Platform**: Linux/WSL2
- **GPU**: RTX 5070 (12GB)
- **Python**: 3.13.2
- **PyTorch**: 2.10.0 nightly + CUDA 12.8

---

**End of Deployment Index**
