# STEVE-1 Operations Runbook

**For**: Production operators and SRE teams
**Version**: 1.0
**Last Updated**: 2025-11-07

---

## Overview

This runbook provides step-by-step procedures for operating STEVE-1 Minecraft AI agents in production.

---

## Daily Operations

### Morning Startup Checklist

**Time Required**: 5 minutes

1. **Activate environment**
   ```bash
   cd /home/neo/STEVE-1
   source ~/miniconda3/bin/activate steve1
   ```

2. **Run health check**
   ```bash
   ./deploy/health_check.py
   ```

   **Expected**: All critical checks pass

   **If fails**: See [Health Check Failures](#health-check-failures)

3. **Check system resources**
   ```bash
   ./deploy/monitor.py
   ```

   **Expected**:
   - GPU memory < 1GB (idle)
   - GPU temperature < 50°C
   - CPU < 20%

4. **Verify disk space**
   ```bash
   df -h .
   ```

   **Expected**: >10GB free

   **If low**: See [Disk Space Management](#disk-space-management)

5. **Check logs for errors**
   ```bash
   tail -n 50 logs/steve1_production.log | grep -i error
   ```

   **Expected**: No errors (or only old errors)

### End of Day Checklist

**Time Required**: 5 minutes

1. **Verify no agents running**
   ```bash
   ps aux | grep "launcher.py" | grep -v grep
   ```

   **Expected**: Empty output

   **If running**: See [Stop Running Agents](#stop-running-agents)

2. **Archive today's recordings** (optional)
   ```bash
   DATE=$(date +%Y%m%d)
   mkdir -p archives/$DATE
   mv data/recordings/*.mp4 archives/$DATE/ 2>/dev/null || true
   ```

3. **Review metrics**
   ```bash
   ./deploy/monitor.py --report $(date +%Y%m%d)
   ```

4. **Check GPU state**
   ```bash
   nvidia-smi
   ```

   **Expected**: Idle, <50°C

---

## Common Procedures

### Launching Single Agent

**Procedure ID**: PROC-001
**Estimated Time**: 10-30 minutes (depending on task)

**Steps**:

1. Prepare prompt
   ```bash
   PROMPT="build a small house"
   ```

2. Launch agent
   ```bash
   ./start_minecraft_builder.sh --prompt "$PROMPT"
   ```

3. Monitor execution
   ```bash
   # In another terminal
   ./deploy/monitor.py --watch --interval 10
   ```

4. Wait for completion
   - Watch for "Agent completed" message
   - Check video output location

5. Review results
   ```bash
   # Check video
   ls -lh data/recordings/agent_*.mp4

   # Check logs
   tail -n 100 logs/steve1_production.log

   # Review status
   cat logs/agent_status.json | jq
   ```

**Success Criteria**:
- Agent status: "completed"
- Video file created
- No errors in logs

### Launching Multi-Agent Team

**Procedure ID**: PROC-002
**Estimated Time**: 15-45 minutes

**Steps**:

1. Determine number of agents
   ```bash
   # Check available GPU memory
   nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits

   # Calculate: free_memory / 2500 = max_agents (max 4)
   ```

2. Launch multi-agent system
   ```bash
   ./deploy/multi_agent.sh --agents 3 --task "build a village"
   ```

3. Monitor all agents
   ```bash
   # Watch logs
   tail -f logs/multi_agent/agent_*.log

   # Check GPU usage
   watch -n 5 nvidia-smi
   ```

4. Wait for all agents to complete
   - Script will wait automatically
   - Press Ctrl+C to stop early (graceful)

5. Review results
   ```bash
   # Check all videos
   ls -lh data/recordings/agent_*.mp4

   # Review individual logs
   cat logs/multi_agent/agent_1.log
   ```

**Success Criteria**:
- All agents completed
- No OOM errors
- Videos for each agent

### Running Test Suite

**Procedure ID**: PROC-003
**Estimated Time**: 30-60 minutes (full suite)

**Steps**:

1. Choose test level
   ```bash
   # Quick test (5 minutes)
   LEVEL="easy"

   # Medium test (15 minutes)
   LEVEL="medium"

   # Full test (60 minutes)
   LEVEL="all"
   ```

2. Run tests
   ```bash
   ./deploy/test_suite.py --difficulty $LEVEL --output-dir test_results
   ```

3. Monitor progress
   ```bash
   tail -f test_results/test_suite.log
   ```

4. Review results
   ```bash
   # Results are printed at end
   # Also saved to: test_results/results_TIMESTAMP.json
   ```

**Success Criteria**:
- Easy tests: 100% pass
- Medium tests: >80% pass
- Hard tests: >60% pass

### Performance Benchmarking

**Procedure ID**: PROC-004
**Estimated Time**: 10 minutes

**Steps**:

1. Ensure no other agents running
   ```bash
   ps aux | grep launcher.py | grep -v grep
   ```

2. Run benchmark
   ```bash
   ./deploy/benchmark.py --output benchmark_$(date +%Y%m%d).json
   ```

3. Review results (printed to console)

4. Compare with baseline
   ```bash
   # Baseline (RTX 5070):
   # - FPS: 25-35
   # - Step time: 30-40ms
   # - GPU memory: 2.5GB
   ```

**Success Criteria**:
- FPS within 20% of baseline
- No errors during benchmark

---

## Incident Response

### Agent Crashed

**Symptoms**: Agent stopped unexpectedly, "failed" status

**Response**:

1. Check logs
   ```bash
   tail -n 200 logs/steve1_production.log | grep -A 10 -B 10 "ERROR"
   ```

2. Identify error type
   - **CUDA OOM**: See [Out of Memory](#out-of-memory)
   - **Java error**: See [Minecraft Environment Issues](#minecraft-environment-issues)
   - **Python error**: See [Application Errors](#application-errors)

3. Retry if transient
   ```bash
   ./start_minecraft_builder.sh --prompt "same prompt" --skip-health
   ```

4. If persistent, escalate with:
   - Full logs
   - Health check output
   - GPU status

### Out of Memory

**Symptoms**: "CUDA out of memory" error

**Response**:

1. Check GPU usage
   ```bash
   nvidia-smi
   ```

2. Kill any hung processes
   ```bash
   pkill -f "launcher.py"
   pkill -f "python.*steve1"
   ```

3. Wait for GPU to clear
   ```bash
   watch -n 1 nvidia-smi
   # Wait until memory usage < 1GB
   ```

4. Reduce concurrent agents
   ```bash
   # Edit deploy/config/production.yaml
   # Reduce max_agents_concurrent
   ```

5. Restart with reduced load

### Minecraft Environment Issues

**Symptoms**: Environment initialization fails, Java errors

**Response**:

1. Verify Java
   ```bash
   export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
   java -version  # Must show 1.8.x
   ```

2. Check Malmo compilation
   ```bash
   ls -lh ~/.minedojo/*/build/libs/*.jar
   ```

   **If missing**: First-run compilation needed (wait 5 minutes)

3. Clear Minecraft cache
   ```bash
   rm -rf ~/.minedojo/*/run
   ```

4. Retry initialization

### GPU Temperature High

**Symptoms**: GPU >85°C, performance degradation

**Response**:

1. Check temperature
   ```bash
   nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader
   ```

2. If >90°C: Stop all agents immediately
   ```bash
   pkill -f "launcher.py"
   ```

3. Wait for cooldown (<60°C)
   ```bash
   watch -n 5 'nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader'
   ```

4. Check cooling system
   - Verify fans running
   - Check for dust buildup
   - Ensure adequate ventilation

5. Resume with reduced load
   - Lower max_agents_concurrent
   - Add delays between launches

### Health Check Failures

**Symptoms**: `./deploy/health_check.py` exits with error

**Response**:

1. Identify failed check (marked with ✗)

2. **Python Version**: Update Python
   ```bash
   # Requires Python 3.10+
   python --version
   ```

3. **CUDA**: Check GPU driver
   ```bash
   nvidia-smi
   python -c "import torch; print(torch.cuda.is_available())"
   ```

4. **Java 8**: Set JAVA_HOME
   ```bash
   export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
   export PATH=$JAVA_HOME/bin:$PATH
   ```

5. **Model Weights**: Re-download missing weights
   ```bash
   ./download_weights.sh
   ```

6. **MineCLIP**: Check CUDA memory
   ```bash
   nvidia-smi
   # Ensure >2GB free
   ```

### Disk Space Low

**Symptoms**: <10GB free space

**Response**:

1. Check space usage
   ```bash
   du -sh data/recordings logs archives
   ```

2. Clear old recordings
   ```bash
   # Keep last 7 days
   find data/recordings -name "*.mp4" -mtime +7 -delete
   ```

3. Rotate logs
   ```bash
   # Keep last 30 days
   find logs -name "*.log" -mtime +30 -delete
   find logs/metrics -name "*.jsonl" -mtime +30 -delete
   ```

4. Archive if needed
   ```bash
   tar -czf archives/old_recordings_$(date +%Y%m%d).tar.gz data/recordings/*.mp4
   rm data/recordings/*.mp4
   ```

---

## Monitoring and Alerting

### Key Metrics to Monitor

| Metric | Warning | Critical | Action |
|--------|---------|----------|--------|
| GPU Memory | >8GB | >10GB | Reduce agents |
| GPU Temp | >80°C | >90°C | Stop agents |
| Disk Free | <20GB | <10GB | Clean up |
| Agent Failures | >20% | >50% | Investigate |

### Real-Time Monitoring

```bash
# Continuous monitoring (recommended during operations)
./deploy/monitor.py --watch --interval 10
```

**Watch for**:
- GPU memory increasing beyond capacity
- Temperature rising above 85°C
- Agent status showing "failed"

### Log Monitoring

```bash
# Watch for errors
tail -f logs/steve1_production.log | grep -i "error\|warning\|critical"
```

**Alert on**:
- "CUDA out of memory"
- "Environment failed to initialize"
- "Agent crashed"

---

## Maintenance Procedures

### Daily Maintenance

**Time**: 10 minutes

```bash
# Check health
./deploy/health_check.py

# Clear old recordings (>7 days)
find data/recordings -name "*.mp4" -mtime +7 -delete

# Review yesterday's metrics
./deploy/monitor.py --report $(date -d yesterday +%Y%m%d)
```

### Weekly Maintenance

**Time**: 30 minutes

```bash
# Full health check
./deploy/health_check.py

# Run test suite
./deploy/test_suite.py --difficulty easy

# Review performance
./deploy/benchmark.py

# Archive old logs
tar -czf logs/archive_$(date +%Y%m%d).tar.gz logs/*.log
find logs -name "*.log" -mtime +30 -delete
```

### Monthly Maintenance

**Time**: 1 hour

```bash
# Full system test
./deploy/test_suite.py --difficulty all

# Performance benchmark
./deploy/benchmark.py --output monthly_benchmark.json

# Backup configuration
tar -czf backup_$(date +%Y%m%d).tar.gz deploy/config/

# Update dependencies (if needed)
conda activate steve1
conda update --all
```

---

## Emergency Procedures

### Emergency Shutdown

**When**: System overheating, critical errors, data corruption risk

```bash
# Stop all agents immediately
pkill -9 -f "launcher.py"
pkill -9 -f "python.*steve1"
pkill -9 -f "java.*minecraft"

# Verify stopped
ps aux | grep -E "launcher|steve1|minecraft" | grep -v grep

# Check GPU
nvidia-smi

# Save current state
cp logs/agent_status.json logs/emergency_backup_$(date +%Y%m%d_%H%M%S).json
```

### System Recovery

**After crash or emergency shutdown**

1. Wait for cooldown
   ```bash
   # GPU temperature <60°C
   nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader
   ```

2. Run health check
   ```bash
   ./deploy/health_check.py
   ```

3. Test with simple task
   ```bash
   ./start_minecraft_builder.sh --prompt "walk forward"
   ```

4. If successful, resume normal operations

### Data Recovery

**Lost recordings or corrupted state**

1. Check backups
   ```bash
   ls -lh archives/
   ```

2. Restore if available
   ```bash
   tar -xzf archives/backup_YYYYMMDD.tar.gz
   ```

3. Rebuild state
   ```bash
   # Re-run health check
   ./deploy/health_check.py

   # Re-run tests
   ./deploy/test_suite.py --difficulty easy
   ```

---

## Contact and Escalation

### Level 1: Operator Actions

- Restart agents
- Clear disk space
- Check logs
- Run health checks

### Level 2: Engineering Escalation

**Escalate if**:
- Repeated crashes (>3 in 1 hour)
- Health checks consistently fail
- Performance degraded >50%
- Unknown errors

**Provide**:
- Output of `./deploy/health_check.py`
- Last 500 lines of logs
- GPU status: `nvidia-smi`
- Description of issue

### Level 3: Critical Issues

**Immediate escalation**:
- GPU hardware failure
- Data corruption
- Security incidents

---

## Appendix

### Useful Commands

```bash
# Quick status
./deploy/monitor.py

# Full health check
./deploy/health_check.py

# Stop all agents
pkill -f launcher.py

# Check GPU
nvidia-smi

# Check disk
df -h .

# View logs
tail -f logs/steve1_production.log

# Monitor GPU continuously
watch -n 2 nvidia-smi
```

### Log Locations

```
logs/
├── steve1_production.log         # Main application log
├── agent_status.json              # Current agent state
├── metrics/
│   └── system_YYYYMMDD.jsonl     # Time-series metrics
└── multi_agent/
    └── agent_N.log                # Per-agent logs
```

### Configuration Files

```
deploy/config/
└── production.yaml                # Main configuration
```

---

**End of Operations Runbook**
