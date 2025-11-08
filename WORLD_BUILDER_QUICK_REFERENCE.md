# STEVE-1 World Builder - Quick Reference Card

## One-Line Setup

```bash
# Start models → Verify health → Run example
./steve1/offline_models/scripts/start_all_models.sh && python deploy/health_check.py && python examples/world_builder_examples.py --example simple
```

## Quick API Reference

### Simple Build

```python
from steve1.world_builder import build

result = build("build a 5x5 platform of dirt")
# Returns: BuildResult(success, total_steps, execution_time, frames)
```

### Advanced Build

```python
from steve1.world_builder import WorldBuilder

builder = WorldBuilder(
    enable_strategic=True,    # Strategic planning
    enable_reactive=True,     # Error recovery
    strategic_interval=100    # Replan every N steps
)

result = builder.build(
    goal="build a house",
    max_steps=2000,
    save_video=True
)

builder.close()
```

### Batch Build

```python
builder = WorldBuilder()
results = builder.build_batch([
    "build a platform",
    "build a wall",
    "build a pillar"
], max_steps_per_goal=500)
```

## Common Building Commands

| Command | Description | Est. Steps |
|---------|-------------|------------|
| `"walk forward for 5 blocks"` | Simple movement | 10-20 |
| `"place 3 dirt blocks in a row"` | Simple placement | 15-30 |
| `"build a 5x5 platform of dirt"` | Medium platform | 100-300 |
| `"build a 5-block high wall"` | Medium wall | 100-300 |
| `"build a 10-block pillar"` | Medium pillar | 50-150 |
| `"build a simple house"` | Complex structure | 500-2000 |

## Configuration Quick Ref

```python
# Disable strategic for simple tasks
builder = WorldBuilder(enable_strategic=False)

# Frequent replanning for complex tasks
builder = WorldBuilder(strategic_interval=50)

# Maximum reliability
builder = WorldBuilder(
    enable_strategic=True,
    enable_reactive=True,
    strategic_interval=50
)
```

## Monitoring & Metrics

```python
# Progress summary
progress = builder.get_progress_summary()
print(f"Progress: {progress['overall_progress']:.1f}%")
print(f"Task: {progress['current_task']}")

# Detailed metrics
metrics = builder.get_metrics()
cache_rate = metrics['controller_metrics']['router'].get('cache_hit_rate', 0)
print(f"Cache hit rate: {cache_rate:.1%}")
```

## Error Handling

```python
result = builder.build("task", max_steps=500)

if result.success:
    print(f"✓ Success! {result.total_steps} steps")
else:
    print(f"✗ Failed: {result.error_message}")
```

## File Locations

| Type | Location |
|------|----------|
| Code | `/home/neo/STEVE-1/steve1/world_builder/` |
| Docs | `/home/neo/STEVE-1/docs/WORLD_BUILDER_*.md` |
| Config | `/home/neo/STEVE-1/config/world_builder.yaml` |
| Examples | `/home/neo/STEVE-1/examples/world_builder_examples.py` |
| Tests | `/home/neo/STEVE-1/tests/test_world_builder.py` |
| Logs | `/home/neo/STEVE-1/logs/world_builder/` |
| Videos | `/home/neo/STEVE-1/data/world_builder_videos/` |

## Model Endpoints

| Model | Port | Purpose | Response Time |
|-------|------|---------|---------------|
| Nemotron | 8083 | Tactical planning | ~100-500ms |
| DeepHermes | 8084 | Strategic planning | ~500-2000ms |
| Celeste | 8086 | Reactive control | ~50-200ms |

## Testing

```bash
# Run all tests
python -m pytest tests/test_world_builder.py -v

# Run specific test
python -m pytest tests/test_world_builder.py::TestPromptGenerator -v

# Run examples
python examples/world_builder_examples.py --example simple
python examples/world_builder_examples.py --example complex
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "All models failed" | Check models: `curl http://localhost:8083/health` |
| CUDA out of memory | Set `enable_strategic=False` or increase interval |
| Agent stuck | Enable reactive: `enable_reactive=True` |
| Slow execution | Check cache rate, increase `strategic_interval` |

## Performance Tips

1. **Enable caching** (on by default) - 40-80% cache hit rate
2. **Adjust strategic interval** - Higher = faster, lower = smarter
3. **Disable strategic for simple tasks** - Reduces overhead
4. **Use batch for similar tasks** - Amortizes model loading

## Key Classes

```python
# Core components
from steve1.world_builder import (
    WorldBuilder,              # Main API
    PromptGenerator,           # Text → STEVE-1 prompts
    WorldStateMonitor,         # Track game state
    ProgressTracker,           # Monitor execution
    HierarchicalController     # Multi-layer control
)

# Data structures
from steve1.world_builder.state_monitor import GameContext
from steve1.world_builder.progress_tracker import Task, ExecutionPlan
from steve1.world_builder.prompt_generator import ActionType
```

## Example Workflow

```python
# 1. Initialize
from steve1.world_builder import WorldBuilder
builder = WorldBuilder(enable_strategic=True)

# 2. Execute
result = builder.build("build a 7x7 platform", max_steps=500)

# 3. Check result
if result.success:
    print(f"✓ Built in {result.total_steps} steps")
    result.save_video("my_build.mp4")

# 4. Get metrics
metrics = builder.get_metrics()
print(f"Steps: {metrics['controller_metrics']['controller']['total_steps']}")

# 5. Cleanup
builder.close()
```

## Environment Variables

```bash
# Optional: Set log level
export WORLD_BUILDER_LOG_LEVEL=DEBUG

# Optional: Set cache directory
export WORLD_BUILDER_CACHE_DIR=/path/to/cache

# Optional: Disable video saving
export WORLD_BUILDER_SAVE_VIDEOS=false
```

## Documentation

- **Full Architecture**: `docs/WORLD_BUILDING_ARCHITECTURE.md`
- **Quick Start Guide**: `docs/WORLD_BUILDER_QUICK_START.md`
- **Multi-Agent Design**: `docs/MULTI_AGENT_COORDINATION.md`
- **Complete Summary**: `WORLD_BUILDER_COMPLETE.md`

## Support

1. Check logs: `logs/world_builder/*.log`
2. Watch videos: `data/world_builder_videos/*.mp4`
3. Run health check: `python deploy/health_check.py`
4. Run tests: `python tests/test_world_builder.py`

---

**Quick Start**: `from steve1.world_builder import build; result = build("your command here")`
