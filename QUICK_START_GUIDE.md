# STEVE-1 Quick Start Guide

**Status:** System Ready ✅
**Hardware:** RTX 5070 Ti (12.8GB VRAM)
**Environment:** steve1 conda environment

---

## Prerequisites Check

Run this first to validate your system:

```bash
bash /home/neo/STEVE-1/health_check.sh
```

Expected output: All checks should show ✓

---

## Three Ways to Run STEVE-1

### Method 1: Quick Run (Recommended for Beginners)

```bash
# Navigate to STEVE-1
cd /home/neo/STEVE-1

# Run with a text prompt
bash run_steve1_agent.sh "chop tree"

# Try different prompts
bash run_steve1_agent.sh "build house"
bash run_steve1_agent.sh "find diamond"
bash run_steve1_agent.sh "explore cave"
```

**Advantages:**
- Automatic environment setup
- No manual configuration needed
- User-friendly interface

### Method 2: Custom Parameters

```bash
# Run with custom settings
bash run_steve1_agent.sh "build house" \
    --gameplay_length 2000 \
    --text_cond_scale 7.0 \
    --save_dirpath custom_videos/
```

**Common Parameters:**
- `--gameplay_length`: Number of steps (default: 1000 = ~33 seconds)
- `--text_cond_scale`: Conditioning strength (default: 6.0)
- `--save_dirpath`: Where to save videos (default: data/generated_videos/)

### Method 3: Direct Python Execution (Advanced)

```bash
# Activate environment
conda activate steve1

# Navigate to STEVE-1 root
cd /home/neo/STEVE-1

# Run directly
python steve1/run_agent/run_agent.py \
    --custom_text_prompt "your prompt here" \
    --gameplay_length 1000
```

**Note:** PYTHONPATH is automatically configured when you activate the steve1 environment.

---

## Example Prompts

### Basic Tasks
```bash
bash run_steve1_agent.sh "chop tree"
bash run_steve1_agent.sh "mine stone"
bash run_steve1_agent.sh "collect wood"
bash run_steve1_agent.sh "hunt animals"
```

### Building
```bash
bash run_steve1_agent.sh "build house"
bash run_steve1_agent.sh "construct bridge"
bash run_steve1_agent.sh "make shelter"
bash run_steve1_agent.sh "create farm"
```

### Exploration
```bash
bash run_steve1_agent.sh "explore cave"
bash run_steve1_agent.sh "find village"
bash run_steve1_agent.sh "search for diamonds"
bash run_steve1_agent.sh "climb mountain"
```

### Creative
```bash
bash run_steve1_agent.sh "build castle"
bash run_steve1_agent.sh "make garden"
bash run_steve1_agent.sh "construct tower"
bash run_steve1_agent.sh "create art"
```

---

## Output & Results

### Video Files
Generated videos are saved to:
```
/home/neo/STEVE-1/data/generated_videos/
```

Format: `{prompt}_{timestamp}.mp4`

### Gameplay Stats
Each run prints:
- Episode length (steps)
- Frame rate (FPS)
- Programmatic evaluation results
- Video file location

---

## Monitoring Performance

### GPU Usage
```bash
# Watch GPU in real-time
watch -n 1 nvidia-smi

# Check VRAM usage
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

### Expected Resources
- **VRAM:** ~2.2GB during inference
- **Loading Time:** ~10 seconds
- **Inference Speed:** ~30ms per step (30 FPS)

---

## Troubleshooting

### Problem: "MineCLIP import error"
**Solution:**
```bash
# Check PYTHONPATH
conda activate steve1
echo $PYTHONPATH  # Should include /home/neo/MineCLIP

# If missing, deactivate and reactivate
conda deactivate
conda activate steve1
```

### Problem: "Weights not found"
**Solution:**
```bash
# Make sure you're in the right directory
cd /home/neo/STEVE-1

# Check weights exist
ls -la data/weights/
```

### Problem: "CUDA out of memory"
**Solution:**
```bash
# Reduce gameplay length
bash run_steve1_agent.sh "your prompt" --gameplay_length 500

# Or close other GPU applications
nvidia-smi  # Check what's using GPU
```

### Problem: "Script not working"
**Solution:**
```bash
# Run health check
bash health_check.sh

# Run integration test
bash test_mineclip_integration.sh

# Check logs for errors
```

---

## Advanced Usage

### Run Integration Tests
```bash
# Comprehensive component test
bash test_mineclip_integration.sh
```

### System Health Check
```bash
# Quick validation
bash health_check.sh
```

### Paper Prompts (Original Research)
```bash
# Generate videos from the STEVE-1 paper
cd /home/neo/STEVE-1
conda activate steve1
python steve1/run_agent/run_agent.py  # Uses paper prompts by default
```

---

## File Locations

### Scripts
- **Health Check:** `/home/neo/STEVE-1/health_check.sh`
- **Integration Test:** `/home/neo/STEVE-1/test_mineclip_integration.sh`
- **Run Agent:** `/home/neo/STEVE-1/run_steve1_agent.sh`

### Models & Weights
- **MineCLIP:** `/home/neo/STEVE-1/data/weights/mineclip/`
- **VPT Model:** `/home/neo/STEVE-1/data/weights/vpt/`
- **STEVE-1 Weights:** `/home/neo/STEVE-1/data/weights/steve1/`

### Output
- **Generated Videos:** `/home/neo/STEVE-1/data/generated_videos/`

### Logs
- **System Logs:** `/home/neo/STEVE-1/logs/`

---

## Command Cheat Sheet

```bash
# Quick health check
bash health_check.sh

# Test system integration
bash test_mineclip_integration.sh

# Run basic agent
bash run_steve1_agent.sh "chop tree"

# Run with custom length (2000 steps ≈ 66 seconds)
bash run_steve1_agent.sh "build house" --gameplay_length 2000

# Run with higher conditioning strength
bash run_steve1_agent.sh "find diamond" --text_cond_scale 8.0

# Check GPU usage
nvidia-smi

# View recent videos
ls -lth data/generated_videos/*.mp4 | head -5

# Activate environment manually
conda activate steve1

# Check PYTHONPATH
echo $PYTHONPATH
```

---

## Getting Help

### Quick Reference
- **This Guide:** `/home/neo/STEVE-1/QUICK_START_GUIDE.md`
- **Full Debug Report:** `/home/neo/STEVE-1/DEBUG_RESOLUTION_REPORT.md`
- **Completion Summary:** `/home/neo/STEVE-1/DEBUGGING_COMPLETE.md`

### Run Validation
```bash
# Ensure system is working
bash health_check.sh

# Test all components
bash test_mineclip_integration.sh
```

### Check Status
```bash
# Environment
conda activate steve1
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Weights
ls -la data/weights/

# Recent outputs
ls -lth data/generated_videos/ | head -10
```

---

## What's Next?

Once you've successfully run basic prompts:

1. **Experiment with Prompts**
   - Try different tasks and building projects
   - Adjust gameplay_length for longer episodes
   - Tune text_cond_scale for prompt strength

2. **Integrate with LLMs**
   - Connect to Nemotron/DeepHermes for dynamic prompts
   - Use LLM to generate creative building instructions
   - Chain multiple agents with LLM coordination

3. **Connect to Eden Control Room**
   - Monitor agent execution in dashboard
   - View real-time metrics and performance
   - Control multiple agents simultaneously

4. **Production Deployment**
   - Set up continuous operation
   - Implement monitoring and alerting
   - Scale to multiple concurrent agents

---

**System Status:** 🟢 READY
**Last Updated:** November 7, 2025
**Quick Command:** `bash run_steve1_agent.sh "chop tree"`
