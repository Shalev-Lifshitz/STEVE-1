# STEVE-1 Single Agent Test Guide

**Status**: 🔄 Weights downloading (948MB, ~6-10 min)
**Goal**: Test one agent in Minecraft before scaling to multi-agent

---

## What's Happening Now

```
✓ Environment verified (steve1, Python 3.10, CUDA enabled)
✓ Packages installed (gym 0.19, torch 2.7.1, steve1)
🔄 Downloading VPT weights (948MB from Azure)
⏳ Downloading MineCLIP weights
⏳ Downloading STEVE-1 prior weights
```

**Estimated time**: 6-10 minutes total

---

## Once Download Completes

### Quick Test (30 seconds)

```bash
cd /home/neo/STEVE-1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate steve1

# Test with simple prompt
python steve1/run_agent/run_agent.py \
  --in_model data/weights/vpt/2x.model \
  --in_weights data/weights/steve1/steve1.weights \
  --prior_weights data/weights/steve1/steve1_prior.pt \
  --text_cond_scale 6.0 \
  --visual_cond_scale 7.0 \
  --gameplay_length 1000 \
  --save_dirpath data/generated_videos/test_chop_tree \
  --custom_text_prompt "chop tree"
```

This will:
1. Load the STEVE-1 agent (~30 seconds)
2. Start Minecraft environment
3. Execute "chop tree" task
4. Record 1000 steps (~1 minute of gameplay)
5. Save video to `data/generated_videos/test_chop_tree/`

---

## Test Scenarios (Easy → Hard)

### 1. Basic Movement (EASY)
```bash
--custom_text_prompt "walk forward"
--gameplay_length 500
```

### 2. Look Around (EASY)
```bash
--custom_text_prompt "look at the sky"
--gameplay_length 500
```

### 3. Resource Gathering (MEDIUM)
```bash
--custom_text_prompt "chop tree"
--gameplay_length 1000
```

### 4. Crafting (MEDIUM)
```bash
--custom_text_prompt "craft wooden planks"
--gameplay_length 1500
```

### 5. Building (HARD)
```bash
--custom_text_prompt "build a house"
--gameplay_length 3000
```

### 6. Combat (HARD)
```bash
--custom_text_prompt "kill a zombie"
--gameplay_length 2000
```

---

## Expected Behavior

### Good Signs ✅
- Agent loads in ~30 seconds
- Minecraft environment starts
- Agent responds to text prompts
- Video saves successfully
- Task completion (even if imperfect)

### Warning Signs ⚠️
- Slow loading (>2 minutes) → GPU issue
- Crash on startup → dependency problem
- Agent doesn't move → prompt processing issue
- No video saved → file permissions

### Critical Issues ❌
- CUDA out of memory → Need 8GB+ VRAM
- Environment won't start → MineRL issue
- Agent always fails → model weights corrupted

---

## Performance Expectations

### Hardware Requirements
- **GPU**: 8GB+ VRAM (RTX 3060, 4060, or better)
- **RAM**: 16GB+
- **Disk**: 10GB for weights + videos

### Success Rates (STEVE-1 Paper)
- Basic movement: ~90%
- Resource gathering: ~75%
- Crafting: ~60%
- Building: ~40%
- Combat: ~30%

**Note**: These are baseline OpenAI model rates. Our offline models (Nemotron/Hermes) may differ initially.

---

## Monitoring Agent Behavior

### Real-Time Logs
```bash
tail -f steve1.log
```

### GPU Usage
```bash
watch -n 1 nvidia-smi
```

### Video Output
```bash
ls -lh data/generated_videos/test_*/
```

---

## Testing with Offline Models

Once basic test works, try with offline models:

```bash
python examples/offline_model_integration.py \
  --prompt "chop tree" \
  --model "nemotron" \
  --gameplay_length 1000
```

This uses:
- **Nemotron** for tactical decisions
- **Hermes** for strategic planning (if enabled)
- **Celeste** for reactive responses (if enabled)

---

## Debugging Issues

### Issue 1: CUDA Out of Memory
```bash
# Reduce model precision
--use_fp16

# Or reduce gameplay length
--gameplay_length 500
```

### Issue 2: Agent Doesn't Move
```bash
# Check text conditioning scale
--text_cond_scale 6.0  # Default: 6.0

# Try simpler prompt
--custom_text_prompt "walk"
```

### Issue 3: Video Not Saving
```bash
# Check directory exists
mkdir -p data/generated_videos/test

# Check permissions
chmod 755 data/generated_videos/
```

### Issue 4: Environment Hangs
```bash
# Kill stuck processes
pkill -f java
pkill -f minecraft

# Restart test
```

---

## Next Steps After Successful Test

### Phase 1: Single Agent Mastery (1-2 hours)
- ✅ Test 5-10 different prompts
- ✅ Verify video generation works
- ✅ Test with offline models
- ✅ Benchmark performance
- ✅ Document success/failure patterns

### Phase 2: Integrate Orchestration Hub (2-3 hours)
- Connect to 88-tool system
- Add file operations
- Add web search
- Add code execution
- Test tool-augmented agent

### Phase 3: Multi-Agent Setup (1-2 hours)
- Launch 2 agents (gatherer + builder)
- Shared Redis state
- Basic coordination
- Test collaboration

### Phase 4: AI Civilization (4 weeks)
- 5-10 agents with specialized roles
- Complex task delegation
- Resource management
- Village building

---

## Success Criteria

### Minimum Viable Test ✅
- [ ] Weights downloaded
- [ ] Agent loads without errors
- [ ] Minecraft environment starts
- [ ] Agent responds to simple prompt ("walk forward")
- [ ] Video saved successfully

### Full Test ✅
- [ ] All minimum criteria met
- [ ] Resource gathering works ("chop tree")
- [ ] Crafting works ("craft wooden planks")
- [ ] Agent completes 3+ different tasks
- [ ] Performance acceptable (<2 sec/step)

### Ready for Multi-Agent ✅
- [ ] All full test criteria met
- [ ] Offline models working
- [ ] Orchestration hub integration tested
- [ ] Agent monitoring tools ready
- [ ] Documented learnings from single agent

---

## Quick Commands Reference

### Start Test
```bash
cd /home/neo/STEVE-1
bash test_single_agent.sh
```

### Run Custom Prompt
```bash
python steve1/run_agent/run_agent.py \
  --custom_text_prompt "YOUR PROMPT HERE" \
  --save_dirpath data/generated_videos/custom
```

### Check Weights Downloaded
```bash
ls -lh data/weights/
# Should see:
# vpt/2x.model (~1GB)
# steve1/steve1.weights (~500MB)
# steve1/steve1_prior.pt (~100MB)
```

### View Generated Video
```bash
ls data/generated_videos/*/
# Videos are saved as .mp4 files
```

### Monitor GPU
```bash
nvidia-smi
```

---

## Files You'll Create

### Generated Videos
```
data/generated_videos/
├── test_chop_tree/
│   └── episode_0.mp4
├── test_walk/
│   └── episode_0.mp4
└── test_build/
    └── episode_0.mp4
```

### Logs
```
steve1.log              # Agent execution log
minecraft.log           # Minecraft server log
```

### Monitoring Data
```
agent_performance.json  # Performance metrics
task_completion.json    # Success/failure tracking
```

---

## What to Document

As you test, note:

1. **Prompt Success Rate**
   - Which prompts work well?
   - Which fail consistently?
   - Any patterns?

2. **Performance Metrics**
   - Steps per second
   - GPU memory usage
   - Agent decision latency

3. **Behavior Patterns**
   - Does agent explore?
   - Does agent get stuck?
   - Does agent adapt to failures?

4. **Technical Issues**
   - Any errors encountered?
   - Workarounds needed?
   - Performance bottlenecks?

This data will be crucial for:
- Multi-agent coordination design
- Offline model tuning
- Unreal Engine migration planning

---

## Timeline

**Right Now**: Weights downloading (6-10 min)
**+10 min**: First test (simple prompt)
**+30 min**: Multiple prompt tests
**+1 hour**: Offline model integration
**+2 hours**: Performance benchmarking
**+3 hours**: Ready for multi-agent

---

**Current Status**: 🔄 Downloading weights
**Next Step**: Run `bash test_single_agent.sh` after download completes
**Goal**: Single agent working → Multi-agent → Unreal Engine

---

See also:
- `QUICK_START.md` - Installation guide
- `OFFLINE_MODELS.md` - Offline model integration
- `MULTI_AGENT_COORDINATION_DESIGN.md` - Multi-agent architecture
