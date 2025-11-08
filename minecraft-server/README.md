# Minecraft Server Infrastructure for STEVE-1

**Status**: Ready for Testing
**Date**: November 7, 2025
**Environment**: steve1 conda environment (Python 3.10)

---

## Overview

This directory contains Minecraft server infrastructure optimized for STEVE-1 AI agent testing with MineRL v1.0.1.

**Key Features**:
- Headless operation (xvfb required for display server)
- Fast reset times (<5 seconds)
- Optimized for AI agent training
- Video recording support
- Multi-agent ready (Redis coordination)
- Performance monitoring

---

## Architecture

```
minecraft-server/
├── README.md                    # This file
├── config/
│   ├── server.properties       # Minecraft server configuration
│   ├── minerl_config.json      # MineRL environment settings
│   └── performance.yaml        # Performance tuning settings
├── scripts/
│   ├── start_server.sh         # Start Minecraft server
│   ├── stop_server.sh          # Stop Minecraft server
│   ├── restart_server.sh       # Restart Minecraft server
│   ├── status.sh               # Check server status
│   └── health_check.sh         # Comprehensive health check
└── logs/
    ├── server.log              # Server execution logs
    ├── agent.log               # Agent interaction logs
    └── performance.log         # Performance metrics
```

---

## Requirements

### System Requirements
- **OS**: Ubuntu/WSL2 Linux
- **Python**: 3.10 (steve1 conda environment)
- **Java**: OpenJDK 21 (installed)
- **Display**: xvfb (for headless operation)
- **RAM**: 16GB+ recommended
- **GPU**: 8GB+ VRAM (for STEVE-1 agent)

### Software Dependencies
- MineRL v1.0.1 (installed)
- gym 0.19.0 (installed)
- torch 2.7.1+cu118 (installed)
- xvfb (NEEDS INSTALLATION - see below)

---

## xvfb Installation

**Note**: xvfb requires sudo access to install.

### Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install -y xvfb x11-xserver-utils xdotool
```

### Verify Installation
```bash
which xvfb-run
# Should return: /usr/bin/xvfb-run
```

### Alternative: Manual xvfb Download
If sudo access is unavailable, xvfb can be run from a user directory (advanced):
```bash
# Download xvfb binaries
wget http://archive.ubuntu.com/ubuntu/pool/main/x/xorg-server/xvfb_1.20.13-1ubuntu1_amd64.deb
dpkg-deb -x xvfb_*.deb ~/xvfb-local/
export PATH=~/xvfb-local/usr/bin:$PATH
```

---

## Quick Start

### 1. Activate Environment
```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1
cd /home/neo/STEVE-1/minecraft-server
```

### 2. Install xvfb (if not already installed)
```bash
# Check if installed
which xvfb-run || echo "xvfb not installed - see Installation section above"
```

### 3. Start Server
```bash
bash scripts/start_server.sh
```

### 4. Check Status
```bash
bash scripts/status.sh
```

### 5. Run Test Agent
```bash
cd /home/neo/STEVE-1
xvfb-run python steve1/run_agent/run_agent.py \
  --custom_text_prompt "walk forward" \
  --gameplay_length 500
```

### 6. Stop Server
```bash
bash scripts/stop_server.sh
```

---

## Server Management

### Start Server
```bash
bash minecraft-server/scripts/start_server.sh
```
**What it does**:
- Checks xvfb availability
- Initializes virtual display
- Starts Minecraft environment
- Validates server health
- Logs startup metrics

**Expected time**: 3-5 seconds

### Stop Server
```bash
bash minecraft-server/scripts/stop_server.sh
```
**What it does**:
- Gracefully shuts down agents
- Closes Minecraft environment
- Cleans up virtual display
- Saves logs

**Expected time**: 1-2 seconds

### Check Status
```bash
bash minecraft-server/scripts/status.sh
```
**Shows**:
- Server running: Yes/No
- xvfb display: Active/Inactive
- Java processes: Count
- Agent connections: Count
- Memory usage: MB
- Uptime: seconds

### Health Check
```bash
bash minecraft-server/scripts/health_check.sh
```
**Checks**:
- xvfb installation
- MineRL environment
- Java version
- Display server
- Port availability
- Resource usage
- Log errors

---

## Configuration

### MineRL Environment Settings
Located: `config/minerl_config.json`

```json
{
  "environment": "MineRLNavigateDense-v0",
  "reset_timeout": 5,
  "step_timeout": 1,
  "max_episode_steps": 1000,
  "render_mode": "rgb_array",
  "video_fps": 20,
  "video_quality": "high"
}
```

**Key Settings**:
- `reset_timeout`: Max time for environment reset (seconds)
- `step_timeout`: Max time per agent step (seconds)
- `max_episode_steps`: Episode length limit
- `render_mode`: Video capture mode
- `video_fps`: Recording framerate

### Performance Tuning
Located: `config/performance.yaml`

```yaml
memory:
  java_heap_min: 2G
  java_heap_max: 4G
  agent_buffer_size: 1024

display:
  xvfb_screen_size: "1024x768x24"
  xvfb_server_num: 99

network:
  max_connections: 10
  timeout_seconds: 30

optimization:
  fast_reset: true
  preload_chunks: true
  disable_weather: true
  disable_mobs: false
```

**Optimization Features**:
- Fast reset: Skip world generation when possible
- Preload chunks: Load world data in advance
- Disable weather: Remove weather effects for performance
- Disable mobs: Optional (affects gameplay)

---

## Performance Optimization

### For Single Agent Testing
```yaml
# config/performance.yaml
memory:
  java_heap_min: 2G
  java_heap_max: 4G

optimization:
  fast_reset: true
  preload_chunks: true
  disable_weather: true
  disable_mobs: false  # Keep for realistic testing
```

### For Multi-Agent Testing (Later)
```yaml
memory:
  java_heap_min: 4G
  java_heap_max: 8G

network:
  max_connections: 20

optimization:
  fast_reset: true
  preload_chunks: true
  disable_weather: true
  disable_mobs: false  # Needed for collaboration
```

### For Video Recording
```json
{
  "render_mode": "rgb_array",
  "video_fps": 30,
  "video_quality": "high",
  "record_observations": true
}
```

---

## Troubleshooting

### Issue 1: xvfb Not Found
**Symptom**: `xvfb-run: command not found`

**Solution**:
```bash
# Install xvfb
sudo apt-get install -y xvfb

# Or check installation
which xvfb-run
```

### Issue 2: Display Error
**Symptom**: `Cannot open display :99`

**Solution**:
```bash
# Kill existing xvfb processes
pkill Xvfb

# Restart server
bash minecraft-server/scripts/restart_server.sh
```

### Issue 3: Java Process Hangs
**Symptom**: Server won't stop, high CPU usage

**Solution**:
```bash
# Force kill Java processes
pkill -9 java

# Clean up and restart
bash minecraft-server/scripts/start_server.sh
```

### Issue 4: MineRL Environment Won't Start
**Symptom**: `Failed to create environment`

**Solution**:
```bash
# Verify MineRL installation
conda activate steve1
python -c "import minerl; print('OK')"

# Check Java version
java -version  # Should be OpenJDK 21

# Try with verbose logging
MINERL_DEBUG=1 bash minecraft-server/scripts/start_server.sh
```

### Issue 5: Slow Performance
**Symptom**: <5 FPS, high latency

**Solution**:
```bash
# Check GPU usage
nvidia-smi

# Reduce video quality
# Edit config/minerl_config.json:
# "video_fps": 20 → 15
# "video_quality": "high" → "medium"

# Enable fast reset
# Edit config/performance.yaml:
# fast_reset: true
```

### Issue 6: Agent Won't Connect
**Symptom**: Agent loads but environment times out

**Solution**:
```bash
# Check server status
bash minecraft-server/scripts/status.sh

# Increase timeout
# Edit config/minerl_config.json:
# "reset_timeout": 5 → 10

# Check logs
tail -f minecraft-server/logs/server.log
```

---

## Monitoring

### Real-Time Logs
```bash
# Server logs
tail -f minecraft-server/logs/server.log

# Agent logs
tail -f minecraft-server/logs/agent.log

# Performance logs
tail -f minecraft-server/logs/performance.log
```

### GPU Monitoring
```bash
watch -n 1 nvidia-smi
```

### Resource Usage
```bash
# CPU and memory
htop

# Disk I/O
iotop
```

### Java Processes
```bash
ps aux | grep java
```

---

## Testing Workflow

### Phase 1: Server Validation (5 minutes)
1. Start server: `bash scripts/start_server.sh`
2. Check status: `bash scripts/status.sh`
3. Run health check: `bash scripts/health_check.sh`
4. Stop server: `bash scripts/stop_server.sh`

### Phase 2: Single Agent Test (10 minutes)
1. Start server
2. Run simple test:
   ```bash
   cd /home/neo/STEVE-1
   xvfb-run python steve1/run_agent/run_agent.py \
     --custom_text_prompt "walk forward" \
     --gameplay_length 500
   ```
3. Verify video generated
4. Check performance logs
5. Stop server

### Phase 3: Multiple Prompts (30 minutes)
1. Start server
2. Test various prompts:
   - "walk forward"
   - "look at the sky"
   - "chop tree"
   - "craft wooden planks"
3. Document success rates
4. Stop server

### Phase 4: Performance Benchmarking (1 hour)
1. Start server with monitoring
2. Run 10 episodes with different prompts
3. Measure:
   - Startup time
   - Reset time
   - Steps per second
   - GPU memory usage
   - CPU usage
4. Optimize config based on findings
5. Stop server

---

## Integration Points

### STEVE-1 Agent
**Location**: `/home/neo/STEVE-1/steve1/run_agent/run_agent.py`

**Usage**:
```bash
xvfb-run python steve1/run_agent/run_agent.py \
  --in_model data/weights/vpt/2x.model \
  --in_weights data/weights/steve1/steve1.weights \
  --prior_weights data/weights/steve1/steve1_prior.pt \
  --custom_text_prompt "YOUR PROMPT" \
  --gameplay_length 1000
```

### Orchestration Hub (Future)
**Location**: `/home/neo/orchestration_hub`

**Integration**:
- REST API endpoints for agent control
- Redis for multi-agent coordination
- Tool access (88 tools available)
- File operations
- Web search
- Code execution

### Multi-Agent System (Future)
**Architecture**:
- Shared world state via Redis
- Role specialization (gatherer, builder, explorer)
- Task delegation system
- Resource management
- Collaborative planning

---

## Performance Metrics

### Target Metrics (Single Agent)
- Startup time: <5 seconds
- Reset time: <3 seconds
- Steps per second: >10 FPS
- GPU memory: <6GB
- CPU usage: <50%
- Agent latency: <200ms

### Target Metrics (Multi-Agent, Future)
- Agents supported: 5-10
- Coordination latency: <500ms
- Shared state sync: <100ms
- Total GPU memory: <12GB
- CPU usage: <80%

---

## File Locations

### Configuration Files
- Server config: `/home/neo/STEVE-1/minecraft-server/config/`
- MineRL settings: `/home/neo/STEVE-1/minecraft-server/config/minerl_config.json`
- Performance tuning: `/home/neo/STEVE-1/minecraft-server/config/performance.yaml`

### Scripts
- Server management: `/home/neo/STEVE-1/minecraft-server/scripts/`
- Health checks: `/home/neo/STEVE-1/minecraft-server/scripts/health_check.sh`
- Status check: `/home/neo/STEVE-1/minecraft-server/scripts/status.sh`

### Logs
- Server logs: `/home/neo/STEVE-1/minecraft-server/logs/server.log`
- Agent logs: `/home/neo/STEVE-1/minecraft-server/logs/agent.log`
- Performance logs: `/home/neo/STEVE-1/minecraft-server/logs/performance.log`

### Model Weights
- VPT model: `/home/neo/STEVE-1/data/weights/vpt/2x.model`
- STEVE-1 weights: `/home/neo/STEVE-1/data/weights/steve1/steve1.weights`
- Prior weights: `/home/neo/STEVE-1/data/weights/steve1/steve1_prior.pt`

### Generated Videos
- Output directory: `/home/neo/STEVE-1/data/generated_videos/`
- Test videos: `/home/neo/STEVE-1/data/generated_videos/test_*/`

---

## Next Steps

### Immediate (Today)
1. **Install xvfb**: `sudo apt-get install -y xvfb`
2. **Test server**: `bash scripts/start_server.sh`
3. **Run first agent**: Simple "walk forward" test
4. **Verify video generation**: Check output directory
5. **Document findings**: Note performance metrics

### Short-Term (This Week)
1. **Test multiple prompts**: 10+ different tasks
2. **Optimize configuration**: Tune for best performance
3. **Benchmark performance**: Measure metrics
4. **Document patterns**: Success/failure analysis
5. **Prepare for multi-agent**: Design coordination system

### Medium-Term (Next 2 Weeks)
1. **Integrate offline models**: Nemotron/Hermes/Celeste
2. **Connect orchestration hub**: 88-tool access
3. **Multi-agent testing**: 2-3 agents collaborating
4. **Redis coordination**: Shared state management
5. **Advanced scenarios**: Village building, resource management

### Long-Term (Next Month)
1. **Unreal Engine migration**: Better graphics, physics
2. **Large-scale multi-agent**: 5-10 agents
3. **Complex tasks**: Advanced collaboration scenarios
4. **Production deployment**: Robust, scalable system
5. **Performance optimization**: Maximum throughput

---

## Resources

### Documentation
- STEVE-1 README: `/home/neo/STEVE-1/README.md`
- Installation guide: `/home/neo/STEVE-1/INSTALLATION_COMPLETE.md`
- Single agent guide: `/home/neo/STEVE-1/SINGLE_AGENT_TEST_GUIDE.md`
- Troubleshooting: `/home/neo/STEVE-1/TROUBLESHOOTING_GUIDE.md`

### External Links
- MineRL: https://minerl.readthedocs.io/
- STEVE-1 Paper: https://arxiv.org/abs/2306.00937
- STEVE-1 Project: https://sites.google.com/view/steve-1

---

**Server Status**: Ready for xvfb installation and testing
**Next Action**: Install xvfb, then run `bash scripts/start_server.sh`
