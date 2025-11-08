# Minecraft Server Quick Reference

**One-page reference for STEVE-1 server operations**

---

## Installation (One-Time)

```bash
# Install xvfb
sudo apt-get install -y xvfb x11-xserver-utils xdotool

# Verify
which xvfb-run  # Should output: /usr/bin/xvfb-run
```

---

## Essential Commands

```bash
# Activate environment
conda activate steve1
cd /home/neo/STEVE-1/minecraft-server

# Health check (25+ validation checks)
bash scripts/health_check.sh

# Start server (3-5 seconds)
bash scripts/start_server.sh

# Check status (real-time dashboard)
bash scripts/status.sh

# Stop server (1-2 seconds)
bash scripts/stop_server.sh

# Restart server
bash scripts/restart_server.sh

# Run test suite (7 automated tests)
bash scripts/test_server.sh
```

---

## Test Agent

```bash
cd /home/neo/STEVE-1

# Simple test (30 seconds)
xvfb-run python steve1/run_agent/run_agent.py \
  --custom_text_prompt "walk forward" \
  --gameplay_length 500

# Resource gathering (1 minute)
xvfb-run python steve1/run_agent/run_agent.py \
  --custom_text_prompt "chop tree" \
  --gameplay_length 1000

# Full test with weights (2-3 minutes)
xvfb-run python steve1/run_agent/run_agent.py \
  --in_model data/weights/vpt/2x.model \
  --in_weights data/weights/steve1/steve1.weights \
  --prior_weights data/weights/steve1/steve1_prior.pt \
  --custom_text_prompt "chop tree" \
  --gameplay_length 1000 \
  --save_dirpath data/generated_videos/test
```

---

## Monitoring

```bash
# Logs
tail -f minecraft-server/logs/server.log
tail -f minecraft-server/logs/agent.log

# GPU usage
watch -n 1 nvidia-smi

# System resources
htop
```

---

## Quick Troubleshooting

```bash
# Server won't start
pkill -f "Xvfb.*:99"
bash minecraft-server/scripts/restart_server.sh

# Agent can't connect
export DISPLAY=:99

# Clean lock files
rm -f /tmp/minecraft-* /tmp/MineRL-*

# Kill all processes
pkill -f "Xvfb"
pkill -f "minecraft"
```

---

## Configuration Files

```bash
# MineRL environment
nano minecraft-server/config/minerl_config.json

# Performance tuning
nano minecraft-server/config/performance.yaml

# Minecraft server
nano minecraft-server/config/server.properties
```

---

## File Locations

```
/home/neo/STEVE-1/
├── minecraft-server/
│   ├── scripts/          # Server management
│   ├── config/           # Configuration
│   └── logs/             # Runtime logs
├── data/
│   ├── weights/          # Model weights
│   └── generated_videos/ # Output videos
└── steve1/run_agent/     # Agent code
```

---

## Performance Targets

- Startup: <5 seconds
- Shutdown: <2 seconds
- Reset: <3 seconds
- FPS: >10 steps/second
- GPU: <6GB memory
- Latency: <200ms

---

## Status Indicators

- Server Running: Xvfb on :99
- Display: DISPLAY=:99
- Environment: steve1 (conda)
- Health: Run `health_check.sh`

---

## Next Steps

1. Install xvfb
2. Run health check
3. Start server
4. Test simple agent
5. Document results

---

**For detailed info**: See `README.md` or `SETUP_GUIDE.md`
