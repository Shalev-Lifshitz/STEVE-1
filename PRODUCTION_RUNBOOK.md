# STEVE-1 Production Runbook

**Quick reference guide for common operational tasks**

## Pre-Flight Checklist

Before deploying agents:

```bash
# 1. Activate environment
conda activate steve1

# 2. Health check
python deploy/health_check.py

# 3. Check GPU
nvidia-smi

# 4. Verify disk space
df -h .

# 5. Test MineCLIP
python -c "from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig; load_mineclip_wconfig(); print('OK')"
```

**Green light criteria:**
- ✅ All health checks pass
- ✅ GPU available with >8GB free
- ✅ Disk space >10GB free
- ✅ MineCLIP loads successfully

---

## Running Agents

### Quick Test Run

```bash
./deploy/quick_start.sh "test prompt"
```

### Production Run with Monitoring

```bash
# Terminal 1: Start dashboard
python deploy/dashboard.py

# Terminal 2: Run agent
python deploy/launcher.py --prompt "build a house"
```

### Long-Running Agent

```bash
# Use process manager for auto-restart
python deploy/process_manager.py start \
    --id prod_agent_001 \
    --command "python deploy/launcher.py --prompt 'complex task'"

# Monitor in separate terminal
python deploy/dashboard.py
```

---

## Monitoring

### System Status

```bash
# Quick status
python deploy/monitor.py

# Continuous monitoring
python deploy/monitor.py --watch --interval 5

# Interactive dashboard
python deploy/dashboard.py
```

### Agent Status

```bash
# Check agent status file
cat logs/agent_status.json | jq '.'

# Monitor agent logs
tail -f logs/launcher_*.log

# Check videos
ls -lh videos/
```

### Process Status

```bash
# List managed processes
python deploy/process_manager.py list

# Check for hung processes
ps aux | grep steve1

# GPU processes
nvidia-smi
```

---

## Common Issues

### Issue: x-transformers error

```bash
conda activate steve1
pip install x-transformers==0.27.1 --force-reinstall
python -c "from x_transformers.x_transformers import ContinuousTransformerWrapper; print('FIXED')"
```

### Issue: CUDA OOM

```bash
# Clear GPU cache
python -c "import torch; torch.cuda.empty_cache(); print('Cache cleared')"

# Or restart with auto-recovery
python deploy/auto_recovery.py
```

### Issue: Agent frozen

```bash
# Graceful stop (Ctrl+C in terminal)
# Or force kill:
pkill -TERM -f launcher.py

# If still running:
pkill -KILL -f launcher.py
```

### Issue: Low disk space

```bash
# Check usage
du -sh logs/ videos/

# Clean old logs (>7 days)
find logs/ -name "*.log" -mtime +7 -delete

# Clean old videos
rm -rf videos/*.mp4

# Or use auto-cleanup
python deploy/auto_recovery.py
```

---

## Emergency Procedures

### Complete System Reset

```bash
# 1. Kill all processes
pkill -TERM -f steve1
sleep 5
pkill -KILL -f steve1

# 2. Clear GPU
python -c "import torch; torch.cuda.empty_cache()"

# 3. Verify clean slate
ps aux | grep steve1
nvidia-smi

# 4. Redeploy
./deploy/production_deploy.sh
```

### Environment Corruption

```bash
# Remove and recreate
conda env remove -n steve1
conda env create -f environment.yml
conda activate steve1

# Verify
python deploy/health_check.py
```

### GPU Reset

```bash
# Check GPU
nvidia-smi

# Clear PyTorch cache
python -c "import torch; torch.cuda.empty_cache()"

# If needed, reset GPU (CAUTION)
sudo nvidia-smi --gpu-reset
```

---

## Maintenance Tasks

### Daily

```bash
# Health check
python deploy/health_check.py

# Check disk space
df -h .

# Check logs for errors
grep -i error logs/launcher_*.log | tail -20
```

### Weekly

```bash
# Clean old logs
find logs/ -name "*.log" -mtime +7 -delete

# Backup important videos
tar -czf videos_backup_$(date +%Y%m%d).tar.gz videos/

# Review system metrics
python deploy/monitor.py --report $(date +%Y%m%d)
```

### Monthly

```bash
# Full environment backup
conda env export > environment_backup_$(date +%Y%m%d).yml

# Dependency audit
conda list --export > packages_$(date +%Y%m%d).txt

# Performance benchmark
python deploy/benchmark.py
```

---

## Performance Tuning

### GPU Utilization

```yaml
# deploy/config/production.yaml
environment:
  cuda_visible_devices: 0  # Specific GPU

agent:
  text_cond_scale: 6.0     # Adjust conditioning
```

### Memory Optimization

```yaml
agent:
  gameplay_length: 500     # Shorter episodes

recording:
  resolution: [320, 180]   # Lower resolution
  fps: 15                  # Lower FPS
```

### Concurrent Agents

```bash
# Multiple agents on different GPUs
CUDA_VISIBLE_DEVICES=0 python deploy/launcher.py --prompt "task1" &
CUDA_VISIBLE_DEVICES=1 python deploy/launcher.py --prompt "task2" &
```

---

## Log Locations

```
logs/
├── deployment_*.log         # Deployment logs
├── launcher_*.log           # Agent execution logs
├── agent_status.json        # Current agent status
├── recovery.jsonl           # Auto-recovery actions
├── auto_recovery.log        # Recovery system log
├── process_state.json       # Process manager state
└── metrics/
    └── system_*.jsonl       # System metrics
```

---

## Quick Commands

```bash
# Deployment
./deploy/production_deploy.sh              # Full deployment
./deploy/quick_start.sh "prompt"           # Quick run

# Agent execution
python deploy/launcher.py --prompt "..."   # Single
python deploy/launcher.py --batch file.txt # Batch

# Monitoring
python deploy/dashboard.py                 # Dashboard
python deploy/monitor.py --watch           # Monitor
python deploy/health_check.py              # Health

# Process management
python deploy/process_manager.py list      # List
python deploy/process_manager.py monitor   # Auto-restart

# Recovery
python deploy/auto_recovery.py             # Auto-recover

# System
nvidia-smi                                 # GPU status
df -h .                                    # Disk space
conda list                                 # Packages
```

---

## Contact & Escalation

**For emergencies:**
1. Check logs: `tail -100 logs/launcher_*.log`
2. Check GPU: `nvidia-smi`
3. Review deployment guide: `PRODUCTION_DEPLOYMENT_GUIDE.md`
4. Try auto-recovery: `python deploy/auto_recovery.py`
5. Full reset: See "Emergency Procedures" above

**Documentation:**
- Full deployment guide: `/home/neo/STEVE-1/PRODUCTION_DEPLOYMENT_GUIDE.md`
- This runbook: `/home/neo/STEVE-1/PRODUCTION_RUNBOOK.md`
- Config reference: `/home/neo/STEVE-1/deploy/config/production.yaml`
