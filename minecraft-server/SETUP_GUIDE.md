# STEVE-1 Minecraft Server Setup Guide

**Quick Start Guide for STEVE-1 AI Agent Testing**

---

## Prerequisites

Before using the Minecraft server, ensure you have:

1. **steve1 conda environment** (Python 3.10)
2. **xvfb** for headless display
3. **Java** (OpenJDK 21 or compatible)
4. **NVIDIA GPU** with 8GB+ VRAM (recommended)
5. **MineRL v1.0.1** installed

---

## Step 1: Install xvfb (One-Time Setup)

xvfb is required for headless Minecraft operation.

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y xvfb x11-xserver-utils xdotool

# Verify installation
which xvfb-run
# Should output: /usr/bin/xvfb-run
```

**Note**: If you don't have sudo access, contact your system administrator.

---

## Step 2: Activate steve1 Environment

Always activate the steve1 conda environment before using the server:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1
```

Verify activation:
```bash
echo $CONDA_DEFAULT_ENV
# Should output: steve1
```

---

## Step 3: Run Health Check

Before starting the server, run a comprehensive health check:

```bash
cd /home/neo/STEVE-1/minecraft-server
bash scripts/health_check.sh
```

**Expected Output**:
```
========================================
STEVE-1 Server Health Check
========================================

System Requirements:
xvfb installation:                       ✓ PASS
Java installation:                       ✓ PASS
Python installation:                     ✓ PASS
...

Overall Status: GOOD
```

**If health check fails**:
- Review failed checks
- Follow installation instructions for missing dependencies
- Re-run health check until all critical checks pass

---

## Step 4: Start the Server

Start the Minecraft server:

```bash
bash scripts/start_server.sh
```

**Expected Output**:
```
========================================
STEVE-1 Minecraft Server Startup
========================================

Running pre-flight checks...

✓ xvfb is installed
✓ steve1 conda environment active
✓ MineRL is installed
✓ Java is installed
✓ No conflicting processes found

Starting server components...

✓ Xvfb started successfully (PID: 12345)

========================================
Server Started Successfully!
========================================

Startup time: 3 seconds
Display server: :99
Xvfb PID: 12345

Server is ready for STEVE-1 agent testing.
```

**Startup time**: 3-5 seconds

---

## Step 5: Check Server Status

Verify the server is running:

```bash
bash scripts/status.sh
```

**Expected Output**:
```
========================================
STEVE-1 Minecraft Server Status
========================================

Xvfb Display Server: RUNNING
  Processes: 1
  PID: 12345
  Uptime: 30s

Conda Environment: steve1
DISPLAY Variable: :99

Overall Status: SERVER READY
```

---

## Step 6: Run a Test Agent

With the server running, test STEVE-1 agent:

### Simple Test (30 seconds)
```bash
cd /home/neo/STEVE-1

xvfb-run python steve1/run_agent/run_agent.py \
  --custom_text_prompt "walk forward" \
  --gameplay_length 500
```

### Resource Gathering (1 minute)
```bash
xvfb-run python steve1/run_agent/run_agent.py \
  --custom_text_prompt "chop tree" \
  --gameplay_length 1000
```

### Full Test with Weights (2-3 minutes)
```bash
xvfb-run python steve1/run_agent/run_agent.py \
  --in_model data/weights/vpt/2x.model \
  --in_weights data/weights/steve1/steve1.weights \
  --prior_weights data/weights/steve1/steve1_prior.pt \
  --text_cond_scale 6.0 \
  --visual_cond_scale 7.0 \
  --custom_text_prompt "chop tree" \
  --gameplay_length 1000 \
  --save_dirpath data/generated_videos/test_chop_tree
```

**What to Expect**:
- Agent loads in ~30 seconds
- Minecraft environment starts
- Agent executes the text prompt
- Video saved to output directory

---

## Step 7: Monitor Agent Execution

### Real-Time Logs
```bash
# Server logs
tail -f minecraft-server/logs/server.log

# Agent logs (if generated)
tail -f minecraft-server/logs/agent.log
```

### GPU Monitoring
```bash
watch -n 1 nvidia-smi
```

### System Resources
```bash
htop
```

---

## Step 8: Stop the Server

When finished testing:

```bash
bash scripts/stop_server.sh
```

**Expected Output**:
```
========================================
STEVE-1 Minecraft Server Shutdown
========================================

Stopping Xvfb (PID: 12345)...
✓ Xvfb stopped
✓ Lock files cleaned up

========================================
Server Stopped Successfully!
========================================

Shutdown time: 1 seconds
```

---

## Common Commands

### Quick Reference

```bash
# Health check
bash minecraft-server/scripts/health_check.sh

# Start server
bash minecraft-server/scripts/start_server.sh

# Check status
bash minecraft-server/scripts/status.sh

# Stop server
bash minecraft-server/scripts/stop_server.sh

# Restart server
bash minecraft-server/scripts/restart_server.sh

# Run test suite
bash minecraft-server/scripts/test_server.sh
```

---

## Troubleshooting

### Issue 1: xvfb not found

**Symptom**: `xvfb-run: command not found`

**Solution**:
```bash
sudo apt-get install -y xvfb
```

### Issue 2: Server won't start

**Symptom**: Start script fails or hangs

**Solution**:
```bash
# Kill any existing processes
pkill -f "Xvfb.*:99"

# Clean up lock files
rm -f /tmp/minecraft-*
rm -f /tmp/MineRL-*

# Restart
bash minecraft-server/scripts/restart_server.sh
```

### Issue 3: Agent can't connect

**Symptom**: Agent loads but environment fails

**Solution**:
```bash
# Check server is running
bash minecraft-server/scripts/status.sh

# Verify DISPLAY variable
echo $DISPLAY  # Should be :99

# Set DISPLAY if needed
export DISPLAY=:99

# Run agent with xvfb-run
xvfb-run python steve1/run_agent/run_agent.py ...
```

### Issue 4: Out of GPU memory

**Symptom**: CUDA out of memory error

**Solution**:
```bash
# Check GPU usage
nvidia-smi

# Kill any GPU processes
pkill -f python

# Reduce gameplay length
--gameplay_length 500  # instead of 1000

# Or reduce video quality in config/minerl_config.json
"video_fps": 15,       # instead of 20
"video_quality": "medium"  # instead of "high"
```

### Issue 5: Slow performance

**Symptom**: <5 FPS, high latency

**Solution**:
1. Edit `config/performance.yaml`:
   ```yaml
   optimization:
     fast_reset: true
     disable_weather: true
   video:
     fps: 15
     quality: "medium"
   ```

2. Reduce render distance in `config/server.properties`:
   ```
   view-distance=6
   simulation-distance=6
   ```

3. Restart server:
   ```bash
   bash minecraft-server/scripts/restart_server.sh
   ```

---

## Performance Optimization

### For Single Agent Testing
- Default settings in `config/performance.yaml` are optimized for single agent
- No changes needed unless experiencing issues

### For Better Video Quality
Edit `config/minerl_config.json`:
```json
{
  "rendering": {
    "video_fps": 30,
    "video_quality": "ultra"
  }
}
```

### For Faster Testing (Less Video Quality)
Edit `config/minerl_config.json`:
```json
{
  "rendering": {
    "video_fps": 15,
    "video_quality": "medium"
  }
}
```

---

## Next Steps

### After Successful Single Agent Test

1. **Test Multiple Prompts** (1-2 hours)
   - Try 10+ different text prompts
   - Document success/failure patterns
   - Measure performance metrics

2. **Integrate Offline Models** (2-3 hours)
   - Connect Nemotron for tactical decisions
   - Connect Hermes for strategic planning
   - Test hybrid agent performance

3. **Connect Orchestration Hub** (2-3 hours)
   - Add 88-tool access
   - Enable file operations
   - Enable web search
   - Enable code execution

4. **Prepare Multi-Agent** (1-2 hours)
   - Update `config/minerl_config.json`:
     ```json
     {
       "multi_agent": {
         "enabled": true,
         "max_agents": 2
       }
     }
     ```
   - Set up Redis coordination
   - Design agent roles (gatherer, builder, etc.)

---

## Configuration Files

### minerl_config.json
Location: `config/minerl_config.json`

Controls MineRL environment, rendering, and optimization settings.

Key settings:
- `environment.reset_timeout`: Environment reset timeout
- `rendering.video_fps`: Video recording FPS
- `optimization.fast_reset`: Enable fast resets
- `multi_agent.enabled`: Enable multi-agent mode

### performance.yaml
Location: `config/performance.yaml`

Controls server performance, memory, and resource limits.

Key settings:
- `memory.java_heap_max`: Java heap size
- `display.xvfb_screen_size`: Display resolution
- `optimization.fast_reset`: Fast reset toggle
- `video.quality`: Video quality setting

### server.properties
Location: `config/server.properties`

Standard Minecraft server properties.

Key settings:
- `view-distance`: Render distance
- `max-players`: Maximum concurrent players
- `difficulty`: Game difficulty
- `gamemode`: Game mode (survival/creative)

---

## File Locations

### Scripts
- Start: `/home/neo/STEVE-1/minecraft-server/scripts/start_server.sh`
- Stop: `/home/neo/STEVE-1/minecraft-server/scripts/stop_server.sh`
- Status: `/home/neo/STEVE-1/minecraft-server/scripts/status.sh`
- Health: `/home/neo/STEVE-1/minecraft-server/scripts/health_check.sh`

### Logs
- Server: `/home/neo/STEVE-1/minecraft-server/logs/server.log`
- Agent: `/home/neo/STEVE-1/minecraft-server/logs/agent.log`
- Performance: `/home/neo/STEVE-1/minecraft-server/logs/performance.log`

### Configuration
- MineRL: `/home/neo/STEVE-1/minecraft-server/config/minerl_config.json`
- Performance: `/home/neo/STEVE-1/minecraft-server/config/performance.yaml`
- Server: `/home/neo/STEVE-1/minecraft-server/config/server.properties`

### Model Weights
- VPT: `/home/neo/STEVE-1/data/weights/vpt/2x.model`
- STEVE-1: `/home/neo/STEVE-1/data/weights/steve1/steve1.weights`
- Prior: `/home/neo/STEVE-1/data/weights/steve1/steve1_prior.pt`

### Generated Videos
- Output: `/home/neo/STEVE-1/data/generated_videos/`

---

## Support

### Documentation
- Main README: `/home/neo/STEVE-1/minecraft-server/README.md`
- Installation: `/home/neo/STEVE-1/INSTALLATION_COMPLETE.md`
- Single Agent Guide: `/home/neo/STEVE-1/SINGLE_AGENT_TEST_GUIDE.md`
- Troubleshooting: `/home/neo/STEVE-1/TROUBLESHOOTING_GUIDE.md`

### Health Check
```bash
bash minecraft-server/scripts/health_check.sh
```

### Logs
```bash
tail -f minecraft-server/logs/server.log
```

---

**Ready to test STEVE-1?**

1. Install xvfb: `sudo apt-get install -y xvfb`
2. Activate environment: `conda activate steve1`
3. Start server: `bash minecraft-server/scripts/start_server.sh`
4. Run agent: See Step 6 above
5. Stop server: `bash minecraft-server/scripts/stop_server.sh`

---

**Server Status**: Ready for xvfb installation and testing
