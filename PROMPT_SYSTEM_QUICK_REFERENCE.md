# STEVE-1 Prompt System - Quick Reference Guide

## How to Use the System (For Developers)

### 1. Simple Text-to-Action (Easiest)

```python
from steve1.run_agent.run_agent import run_agent
from steve1.data.text_alignment.vae import load_vae_model
from steve1.utils.embed_utils import get_prior_embed
from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig
from steve1.config import PRIOR_INFO, DEVICE

# 1. Load models
mineclip = load_mineclip_wconfig()
prior = load_vae_model(PRIOR_INFO)

# 2. Create embedding from text prompt
prompt = "chop down tree"
goal_embed = get_prior_embed(prompt, mineclip, prior, DEVICE)

# 3. Run agent with embedding
run_agent(
    prompt_embed=goal_embed,
    gameplay_length=1000,  # 30-60 seconds
    save_video_filepath="output.mp4",
    in_model="data/weights/vpt/2x.model",
    in_weights="data/weights/steve1/steve1.weights",
    cond_scale=6.0  # Strength of goal conditioning
)
```

**What's happening:**
1. MineCLIP converts text → 512-dim embedding
2. Prior model conditions embedding
3. Agent fuses embedding with vision
4. Policy outputs actions that align with text

### 2. Hierarchical Planning (Advanced)

```python
from steve1.world_builder import WorldBuilder

# Create builder with all three layers
builder = WorldBuilder(
    enable_strategic=True,      # Use Hermes for planning
    enable_reactive=True,       # Use Celeste for safety
    strategic_interval=100      # Replan every 100 steps
)

# Execute complex task
result = builder.build(
    goal="build a simple house with walls and roof",
    max_steps=1000,
    save_video=True
)

print(f"Success: {result.success}")
print(f"Steps taken: {result.total_steps}")
print(f"Blocks placed: {result.blocks_placed}")
```

**Control layers:**
- **Strategic**: "build a house" → ["gather wood", "build walls", "build roof"]
- **Tactical**: "gather wood" → "chop tree and collect wood"
- **Reactive**: health < 5 → "run away from danger"

### 3. Custom Prompt Generation

```python
from steve1.world_builder.prompt_generator import PromptGenerator

generator = PromptGenerator()

# Method 1: From action type
prompt = generator.generate(
    action_type=ActionType.BUILDING,
    block_type="dirt",
    width=5,
    height=3,
    structure="wall"
)
# Output: "create a 5x3 wall of dirt"

# Method 2: From description
prompt = generator.generate_from_description(
    "build a wooden platform 10 blocks wide"
)
# Output: "build a 10x platform of wood"

# Method 3: Building sequences
prompts = generator.generate_building_sequence(
    structure="room",
    material="stone",
    dimensions=(5, 5, 5)
)
# Output: ["build 5-block walls...", "build 5x5 roof..."]

# Validate prompt
is_valid = generator.validate_prompt(prompt)
```

### 4. Offline Model Integration

```python
from steve1.offline_models import (
    OfflineModelRouter,
    TaskType,
    create_steve1_offline_agent
)

# Initialize model router
router = OfflineModelRouter(
    primary_model="nemotron",        # Tool calling
    fallback_chain=["hermes", "celeste"],
    enable_caching=True
)

# Create offline agent
agent = create_steve1_offline_agent(
    enable_strategic=True,
    strategic_interval=50
)

# Decide action based on game state
action = agent.decide_action(
    observation=current_obs,
    goal_text="build house"
)
```

**Model specializations:**
- **Nemotron (8083)**: Action planning & tool use
- **Hermes (8084)**: Strategic reasoning
- **Celeste (8082)**: Fast reactive decisions

### 5. State Monitoring & Context

```python
from steve1.world_builder.state_monitor import WorldStateMonitor

monitor = WorldStateMonitor(history_size=100)

# Update with each observation
context = monitor.update(minedojo_observation)

# Access game context
print(f"Health: {context.health}")
print(f"Inventory: {context.inventory}")
print(f"Position: {context.position}")
print(f"Nearby: {context.nearby_entities}")

# Use for decision making
if context.health < 5:
    action = "eat food"
elif "zombie" in context.nearby_entities:
    action = "sprint away"
```

---

## Key Files & Their Roles

| File | Purpose | Key Classes |
|------|---------|------------|
| `prompt_generator.py` | Prompt template system | `PromptGenerator`, `ActionType` |
| `paper_prompts.py` | Predefined prompts | `TEXT_PROMPTS`, embedding loaders |
| `MineRLConditionalAgent.py` | Agent with embedding input | `MineRLConditionalAgent` |
| `embed_conditioned_policy.py` | Policy network with fusion | `MinecraftPolicy`, `MinecraftAgentPolicy` |
| `hierarchical_controller.py` | Multi-layer control | `StrategicPlanner`, `TacticalPlanner`, `ReactiveController` |
| `state_monitor.py` | Game state tracking | `GameContext`, `WorldStateMonitor` |
| `progress_tracker.py` | Task execution monitoring | `Task`, `ProgressTracker` |
| `model_router.py` | Offline model management | `OfflineModelRouter`, `ModelRegistry` |

---

## Architecture Decision Map

**Choose based on your use case:**

### Use Case 1: "Run Simple Actions"
```
Text Prompt
  ↓
MineCLIP Encoding
  ↓
STEVE-1 Agent
  ↓
Minecraft Action
```
**Code:** `run_agent.py` with custom text prompt
**Time:** 30-60 seconds

### Use Case 2: "Build Structures"
```
Goal: "Build house"
  ↓
Strategic Planning (Hermes)
  ↓
For each step:
  ├→ Tactical Planning (Nemotron)
  ├→ Reactive Safety Check (Celeste)
  └→ STEVE-1 Agent Execution
  ↓
Result with metrics
```
**Code:** `WorldBuilder.build()`
**Time:** 2-5 minutes

### Use Case 3: "Smart Decision Making"
```
Game State
  ↓
Context Extraction
  ↓
Offline Model Router
  ├→ Emergency Check (rule-based)
  ├→ Strategic Planning (if needed)
  ├→ Tactical Action (Nemotron)
  └→ Reactive Control (Celeste)
  ↓
Action Prompt
```
**Code:** `STEVE1OfflineAdapter.decide_action()`
**Time:** Real-time

---

## Common Patterns

### Pattern 1: Adding a New Game Action

```python
# 1. Add to prompt generator
INTERACTION_TEMPLATES = PromptTemplate(
    action_type=ActionType.INTERACTION,
    templates=[
        "pull the lever",
        "activate the lever"
    ],
    required_params=[],
    optional_params=["target"]
)

# 2. Register in PromptGenerator.__init__
self.templates[ActionType.INTERACTION] = INTERACTION_TEMPLATES

# 3. Use it
prompt = generator.generate(
    ActionType.INTERACTION
)
```

### Pattern 2: Custom Planning Logic

```python
class CustomStrategicPlanner(StrategicPlanner):
    def plan(self, goal, context=None):
        # Your custom logic
        steps = self._custom_planning_algorithm(goal)
        return StrategicPlan(
            goal=goal,
            steps=steps,
            estimated_duration=len(steps) * 100
        )
```

### Pattern 3: Progress Monitoring

```python
builder = WorldBuilder()
result = builder.build("build castle", max_steps=5000)

# Check progress
metrics = builder.controller.get_metrics()
print(metrics['controller']['total_steps'])
print(metrics['progress_tracker']['current_task'])

# Save video of execution
result.save_video("castle_build.mp4")
```

---

## Important Parameters

### Agent Conditioning Scale
```python
cond_scale = 0.0   # No conditioning (random actions)
cond_scale = 3.0   # Weak goal influence
cond_scale = 6.0   # Default (recommended)
cond_scale = 10.0  # Strong goal focus
```

### Planning Interval
```python
strategic_interval = 50    # Replan every 50 steps (frequent)
strategic_interval = 100   # Replan every 100 steps (balanced)
strategic_interval = 500   # Replan every 500 steps (infrequent)
```

### Task Completion Criteria
```python
CompletionCriteria.INVENTORY_BASED  # Check inventory for items
CompletionCriteria.POSITION_BASED   # Check if location reached
CompletionCriteria.TIME_BASED       # Complete after N steps
CompletionCriteria.VISION_BASED     # Vision verification (future)
CompletionCriteria.MANUAL           # Human marking
```

---

## Debugging & Validation

### Check if Prompt is Valid

```python
generator = PromptGenerator()
is_valid = generator.validate_prompt("build a 5x5 platform")

# Checks:
# ✓ Length <= 100 chars
# ✓ Contains valid action verb
# ✓ Reasonable complexity
```

### Monitor Model Health

```python
router = OfflineModelRouter()
health = router._check_health(ModelRegistry.get("nemotron"))

if not health:
    print("Nemotron down, falling back to Hermes")
    # Automatically uses fallback chain
```

### Get Execution Metrics

```python
builder = WorldBuilder()
result = builder.build("build castle")

# Detailed metrics
metrics = builder.get_metrics()
print(metrics['controller']['total_steps'])
print(metrics['state_monitor']['context_history'])
print(metrics['progress_tracker']['completed_tasks'])
print(metrics['router']['cache_hits'])
```

---

## Troubleshooting

### Issue: "Agent not following prompt"
**Solution:** Increase `cond_scale` (6.0 → 8.0)

### Issue: "Action generation is slow"
**Solution:** Check offline models running on correct ports (8082-8084)

### Issue: "Prompt rejected as invalid"
**Solution:** Keep prompt < 100 chars with valid action verbs

### Issue: "Task timing out"
**Solution:** Reduce `max_steps` or adjust `timeout` in progress tracker

### Issue: "Models not available"
**Solution:** Start offline model servers or disable strategic planning

---

## Performance Tips

1. **Batch operations**: Use `builder.build_batch()` for multiple tasks
2. **Caching**: Keep `enable_caching=True` in OfflineModelRouter
3. **GPU memory**: Monitor with `torch.cuda.memory_allocated()`
4. **Model selection**: Use Celeste (fastest) for latency-critical tasks

---

## Next Steps for Developers

1. **Read full analysis**: See `STEVE1_PROMPT_SYSTEM_ANALYSIS.md`
2. **Explore examples**: Check `examples/world_builder_examples.py`
3. **Run tests**: `pytest tests/test_world_builder.py`
4. **Extend system**: Follow "Adding New Capabilities" section above

---

**Last updated**: November 8, 2025
**Status**: Production core, developing advanced features
