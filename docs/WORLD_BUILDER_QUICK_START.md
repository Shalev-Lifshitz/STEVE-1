# STEVE-1 World Builder - Quick Start Guide

## Overview

The STEVE-1 World Builder enables complex Minecraft building tasks through natural language commands. It uses a hierarchical control architecture with offline language models for planning and STEVE-1 for execution.

## Prerequisites

- **GPU**: NVIDIA RTX 5070 or better (PyTorch 2.10.0.dev with sm_120 support)
- **RAM**: 16GB minimum, 32GB recommended
- **Storage**: ~50GB for model weights
- **OS**: Ubuntu 20.04+ or WSL2

## Quick Start

### 1. Install Dependencies

```bash
cd /home/neo/STEVE-1
pip install -r requirements.txt
```

### 2. Start Offline Model Servers

The world builder uses three offline models:

```bash
# Terminal 1: Nemotron ACE Reason (Tactical Planning)
# Port: 8083

# Terminal 2: DeepHermes 70B (Strategic Planning)
# Port: 8084

# Terminal 3: Celeste 32B (Reactive Control)
# Port: 8086

# Or use the startup script:
./steve1/offline_models/scripts/start_all_models.sh
```

### 3. Verify Model Health

```bash
python deploy/health_check.py --check-models
```

Expected output:
```
✓ Nemotron (8083): Healthy
✓ DeepHermes (8084): Healthy
✓ Celeste (8086): Healthy
```

### 4. Run Your First Build

```python
from steve1.world_builder import build_simple_structure

# Build a 5x5 dirt platform
result = build_simple_structure(
    structure_type="platform",
    size=5,
    material="dirt"
)

print(f"Success: {result.success}")
print(f"Steps: {result.total_steps}")
print(f"Time: {result.execution_time:.1f}s")
```

Or use the command line:

```bash
python -m steve1.world_builder.world_builder
```

## Basic Usage

### Simple Building Tasks

```python
from steve1.world_builder import build

# Simple tasks
result = build("walk forward for 10 blocks")
result = build("place 5 dirt blocks in a row")
result = build("gather wood from trees")
```

### Medium-Complexity Structures

```python
# Build a platform
result = build("build a 7x7 platform of cobblestone", max_steps=500)

# Build a wall
result = build("build a 10-block high wall of stone", max_steps=500)

# Build a pillar
result = build("build a 15-block high pillar", max_steps=300)
```

### Complex Multi-Step Building

```python
from steve1.world_builder import WorldBuilder

builder = WorldBuilder(
    enable_strategic=True,      # Enable strategic planning
    strategic_interval=50,      # Replan every 50 steps
    enable_reactive=True        # Enable error recovery
)

# Complex task with strategic planning
result = builder.build(
    goal="build a simple house with walls and a door",
    max_steps=2000,
    save_video=True,
    video_path="my_house.mp4"
)

print(f"Blocks placed: {result.blocks_placed}")
print(f"Video saved: my_house.mp4")

builder.close()
```

## Configuration

### Basic Configuration

```python
builder = WorldBuilder(
    vpt_model='data/weights/vpt/2x.model',
    steve1_weights='data/weights/steve1/steve1.weights',
    prior_weights='data/weights/steve1/steve1_prior.pt',
    cond_scale=6.0,              # Conditioning scale
    enable_strategic=True,        # Strategic planning
    enable_reactive=True,         # Error recovery
    strategic_interval=100        # Replan interval
)
```

### Advanced Configuration

Use YAML config file:

```python
import yaml

with open('config/world_builder.yaml') as f:
    config = yaml.safe_load(f)

# Access configuration
strategic_config = config['strategic_layer']
tactical_config = config['tactical_layer']
```

## Building Vocabulary

### Supported Materials

- dirt
- stone
- cobblestone
- wood / wood_planks
- brick
- sandstone

### Supported Structures

- **platform**: Flat horizontal surface
- **wall**: Vertical barrier
- **pillar**: Vertical column
- **room**: Enclosed space with walls
- **house**: Room with door and roof
- **bridge**: Path over gap/water
- **tower**: Tall multi-level structure

### Example Commands

```python
# Platforms
build("build a 5x5 platform of dirt")
build("create a 10x10 stone platform")

# Walls
build("build a 5-block high wall")
build("create a stone wall 8 blocks high")

# Pillars
build("build a 15-block high pillar")
build("create a cobblestone pillar")

# Rooms
build("build a 5x5x5 room with stone walls")
build("create a small room with door")

# Complex
build("build a simple house with walls, door, and roof")
build("build a bridge across the river")
build("create a 20-block tower")
```

## Monitoring Progress

### Real-Time Progress

```python
builder = WorldBuilder()

# Start building
result = builder.build("build a 7x7 platform", max_steps=500)

# Get progress summary
progress = builder.get_progress_summary()
print(f"Progress: {progress['overall_progress']:.1f}%")
print(f"Current task: {progress['current_task']}")
print(f"Tasks completed: {progress['completed_tasks']}/{progress['total_tasks']}")
```

### Metrics Monitoring

```python
# Get detailed metrics
metrics = builder.get_metrics()

# Controller metrics
print(f"Total steps: {metrics['controller_metrics']['controller']['total_steps']}")

# State monitor
print(f"Health: {metrics['controller_metrics']['state_monitor']['current_health']}")

# Model router
print(f"Cache hit rate: {metrics['controller_metrics']['router'].get('cache_hit_rate', 0):.1%}")
```

## Error Handling

### Automatic Error Recovery

```python
builder = WorldBuilder(enable_reactive=True)

# Reactive layer handles:
# - Low health situations
# - Hostile mob encounters
# - Stuck/blocked states
# - Environmental hazards

result = builder.build("build a long path", max_steps=500)
```

### Manual Error Handling

```python
try:
    result = builder.build("build a house", max_steps=1000)

    if result.success:
        print("✓ Build successful!")
    else:
        print(f"✗ Build failed: {result.error_message}")

except Exception as e:
    print(f"Error: {e}")
```

## Examples

### Sequential Building

Build a structure step-by-step:

```python
builder = WorldBuilder()

steps = [
    "build a 5x5 platform of wood planks",
    "build 4 walls around the platform",
    "build a flat roof",
    "create a door opening"
]

for step in steps:
    result = builder.build(step, max_steps=200)
    if not result.success:
        print(f"Failed at: {step}")
        break

builder.close()
```

### Batch Building

Execute multiple independent tasks:

```python
from steve1.world_builder import WorldBuilder

builder = WorldBuilder()

tasks = [
    "build a 3x3 platform",
    "build a 5-block pillar",
    "build a small wall"
]

results = builder.build_batch(tasks, max_steps_per_goal=300)

for task, result in zip(tasks, results):
    status = "✓" if result.success else "✗"
    print(f"{status} {task}")

builder.close()
```

## Running Examples

### Pre-Built Examples

```bash
# Run all examples
python examples/world_builder_examples.py --example all

# Run specific examples
python examples/world_builder_examples.py --example simple
python examples/world_builder_examples.py --example medium
python examples/world_builder_examples.py --example complex
```

### Available Examples

1. **Simple Tasks**: Basic movement and placement
2. **Medium Structures**: Platforms, walls, pillars
3. **Complex Building**: Houses with multiple components
4. **Sequential Building**: Multi-step construction
5. **Metrics Monitoring**: Track execution metrics
6. **Error Recovery**: Demonstrate reactive control

## Testing

### Run Test Suite

```bash
# Run all tests
python -m pytest tests/test_world_builder.py -v

# Run specific test class
python -m pytest tests/test_world_builder.py::TestPromptGenerator -v

# Run with coverage
python -m pytest tests/test_world_builder.py --cov=steve1.world_builder
```

### Manual Testing

```bash
# Test prompt generation
python -c "from steve1.world_builder import generate_prompt; print(generate_prompt('build a wall'))"

# Test state monitoring
python -c "from steve1.world_builder import WorldStateMonitor; m = WorldStateMonitor(); print(m)"
```

## Troubleshooting

### Common Issues

#### 1. Models Not Responding

**Symptom**: `All models failed` error

**Solution**:
```bash
# Check model health
curl http://localhost:8083/health  # Nemotron
curl http://localhost:8084/health  # DeepHermes
curl http://localhost:8086/health  # Celeste

# Restart models if needed
./steve1/offline_models/scripts/start_all_models.sh
```

#### 2. CUDA Out of Memory

**Symptom**: `CUDA out of memory` error

**Solution**:
```python
# Reduce batch size or use smaller models
builder = WorldBuilder(
    enable_strategic=False,  # Disable strategic layer if needed
    strategic_interval=200   # Reduce planning frequency
)
```

#### 3. Agent Stuck

**Symptom**: No progress for many steps

**Solution**:
```python
# Enable reactive layer for better recovery
builder = WorldBuilder(enable_reactive=True)

# Or manually check progress
progress = builder.get_progress_summary()
if progress['current_task_progress'] < 10:  # Less than 10% after many steps
    # Consider restarting or simplifying task
    pass
```

#### 4. Slow Execution

**Symptom**: Very slow task execution

**Solution**:
```python
# Enable caching
builder = WorldBuilder()
builder.controller.router.enable_caching = True

# Or reduce strategic planning frequency
builder = WorldBuilder(strategic_interval=200)
```

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

builder = WorldBuilder()
result = builder.build("test task", max_steps=100)
```

## Performance Tips

### 1. Enable Caching

Caching reduces model inference time for repeated prompts:

```python
# Caching is enabled by default
builder = WorldBuilder()

# Check cache statistics
metrics = builder.get_metrics()
print(f"Cache hits: {metrics['controller_metrics']['router']['cache_hits']}")
```

### 2. Optimize Planning Intervals

Strategic planning is expensive. Optimize intervals:

```python
# For simple tasks: disable strategic planning
builder = WorldBuilder(enable_strategic=False)

# For complex tasks: use moderate intervals
builder = WorldBuilder(strategic_interval=100)

# For very complex tasks: use frequent replanning
builder = WorldBuilder(strategic_interval=50)
```

### 3. Batch Similar Tasks

When possible, batch similar tasks:

```python
tasks = [
    "build a 3x3 platform",
    "build a 4x4 platform",
    "build a 5x5 platform"
]

results = builder.build_batch(tasks)
```

## Next Steps

- **Advanced Usage**: See `docs/WORLD_BUILDING_ARCHITECTURE.md`
- **Multi-Agent**: See section on multi-agent coordination
- **Custom Templates**: Create custom structure templates
- **API Reference**: Full API documentation

## Support

For issues and questions:
- Check logs in `logs/world_builder/`
- Review saved videos in `data/world_builder_videos/`
- Examine trajectory data in `data/trajectories/`

## Version

World Builder v1.0.0
