# STEVE-1 Offline Model Integration

Complete guide for running STEVE-1 with local offline models instead of external APIs.

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Quick Start](#quick-start)
4. [Configuration](#configuration)
5. [Model Selection](#model-selection)
6. [Performance Optimization](#performance-optimization)
7. [Benchmarking](#benchmarking)
8. [Troubleshooting](#troubleshooting)

## Overview

STEVE-1 Offline Model Integration replaces external API dependencies with local model inference, enabling:

- **Fully offline operation**: No external API calls required
- **Multi-model routing**: Intelligent routing between specialized models
- **Low latency**: Optimized for real-time gameplay (<100ms decisions)
- **Cost-free inference**: No API costs
- **Privacy**: All processing happens locally

### Available Models

| Model | Port | Specialization | Best For |
|-------|------|----------------|----------|
| **Nemotron** | 8083 | Tool calling & action planning | Executing specific actions, tool use |
| **Hermes** | 8084 | Strategic reasoning | Long-term planning, goal breakdown |
| **Celeste** | 8082 | Fast reactive decisions | Emergency reactions, quick responses |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    STEVE-1 Agent                        │
│  ┌───────────────────────────────────────────────────┐  │
│  │         VPT (Video Pre-Training) Model            │  │
│  │            + MineCLIP Embeddings                  │  │
│  └───────────────────────────────────────────────────┘  │
│                          ↓                              │
│  ┌───────────────────────────────────────────────────┐  │
│  │        STEVE1 Offline Adapter (NEW)               │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  Strategic Layer (Hermes - 8084)            │  │  │
│  │  │  - High-level planning every N steps        │  │  │
│  │  │  - Goal decomposition                       │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  Tactical Layer (Nemotron - 8083)           │  │  │
│  │  │  - Action planning                          │  │  │
│  │  │  - Tool selection                           │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  Reactive Layer (Celeste - 8082)            │  │  │
│  │  │  - Emergency responses (<100ms)             │  │  │
│  │  │  - Danger avoidance                         │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────┘  │
│                          ↓                              │
│  ┌───────────────────────────────────────────────────┐  │
│  │         Model Router + Cache                      │  │
│  │  - Request routing                                │  │
│  │  - Response caching (5min TTL)                    │  │
│  │  - Fallback chain                                 │  │
│  │  - Performance monitoring                         │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### Three-Layer Decision Making

1. **Strategic Layer** (Hermes - runs every 100 steps)
   - Analyzes overall goal
   - Creates multi-step plan
   - Considers game context

2. **Tactical Layer** (Nemotron - runs every step)
   - Plans specific actions
   - Selects tools/items
   - Executes plan steps

3. **Reactive Layer** (Celeste - emergency only)
   - Detects dangers (low health, mobs)
   - Fast emergency responses
   - Survival prioritization

## Quick Start

### 1. Start Local Model Servers

Ensure your local LLM servers are running:

```bash
# Check running servers
ps aux | grep llama-server

# You should see:
# - Port 8083: Nemotron (action planning)
# - Port 8084: Hermes (reasoning)
# - Port 8082: Celeste (fast response)
```

### 2. Basic Usage

```python
from steve1.offline_models import create_steve1_offline_agent

# Create adapter
adapter = create_steve1_offline_agent(
    enable_strategic=True,
    strategic_interval=100,
    primary_model="nemotron"
)

# Use in game loop
for step in range(1000):
    # Get decision from offline models
    action_desc, metadata = adapter.decide_action(
        observation=obs,
        goal_text="chop tree",
        context=game_context
    )

    # Execute with VPT
    minerl_action = agent.get_action(obs, goal_embed)
    obs, reward, done, info = env.step(minerl_action)
```

### 3. Run Example

```bash
cd /home/neo/STEVE-1

# Run with Nemotron for action planning
python examples/offline_model_integration.py \
    --goal "chop tree" \
    --model nemotron \
    --steps 1000

# Run with Hermes for strategic tasks
python examples/offline_model_integration.py \
    --goal "build house" \
    --model hermes \
    --steps 2000

# Run comparison demo
python examples/offline_model_integration.py --demo comparison
```

## Configuration

### Adapter Configuration

```python
from steve1.offline_models import STEVE1OfflineAdapter, OfflineModelRouter

# Create custom router
router = OfflineModelRouter(
    primary_model="nemotron",
    fallback_chain=["hermes", "celeste"],
    enable_caching=True,
    cache_ttl=300  # 5 minutes
)

# Create adapter with custom settings
adapter = STEVE1OfflineAdapter(
    router=router,
    enable_strategic=True,
    strategic_interval=100,  # Run strategic planning every 100 steps
    enable_caching=True
)
```

### Model Router Configuration

```python
from steve1.offline_models import OfflineModelRouter, TaskType

router = OfflineModelRouter(
    primary_model="nemotron",       # Primary model
    fallback_chain=["hermes"],      # Fallback if primary fails
    enable_caching=True,            # Enable response caching
    cache_ttl=300                   # Cache time-to-live (seconds)
)

# Route by task type
response = router.chat_completion(
    messages=[{"role": "user", "content": "Plan next action"}],
    task_type=TaskType.ACTION_PLANNING,  # Will use Nemotron
    temperature=0.7,
    max_tokens=512
)
```

### OpenAI-Compatible API

For drop-in replacement of OpenAI client:

```python
from steve1.offline_models import create_offline_client

# Create client (OpenAI-compatible interface)
client = create_offline_client(
    primary_model="nemotron",
    enable_caching=True
)

# Use like OpenAI API
response = client.create(
    messages=[
        {"role": "user", "content": "What should I do next?"}
    ],
    model="gpt-3.5-turbo",  # Ignored, kept for compatibility
    temperature=0.7,
    max_tokens=512
)

content = response["choices"][0]["message"]["content"]
```

## Model Selection

### When to Use Each Model

#### Nemotron (Port 8083)
**Best for**: Action planning, tool calling, executing tasks

```python
# Examples of Nemotron tasks
goals = [
    "chop tree",
    "mine stone",
    "craft wooden planks",
    "place torch",
    "attack zombie"
]

adapter = create_steve1_offline_agent(primary_model="nemotron")
```

**Characteristics**:
- Specialized in tool calling
- Good at action sequences
- Fast inference (~200-500ms)

#### Hermes (Port 8084)
**Best for**: Strategic reasoning, planning, complex goals

```python
# Examples of Hermes tasks
goals = [
    "build a house",
    "survive the night",
    "prepare for mining expedition",
    "gather resources for farming"
]

adapter = create_steve1_offline_agent(primary_model="hermes")
```

**Characteristics**:
- Deep reasoning capability
- Better context understanding
- Slower inference (~500-1000ms)

#### Celeste (Port 8082)
**Best for**: Fast reactions, emergency situations

```python
# Celeste automatically activates for emergencies
# No need to select explicitly

# Triggers:
# - Health < 4.0
# - Dangerous mobs nearby (zombie, creeper, skeleton, spider)
# - Explicit reactive task type
```

**Characteristics**:
- Ultra-fast inference (<100ms)
- Simple responses
- Emergency-optimized

### Auto-Routing

The adapter automatically routes to appropriate models:

```python
# Strategic planning: Hermes
adapter.decide_action(
    observation=obs,
    goal_text="build shelter and gather food",
    force_strategic=True  # Force strategic planning
)

# Tactical planning: Nemotron
adapter.decide_action(
    observation=obs,
    goal_text="chop tree",
)

# Emergency: Celeste (automatic)
low_health_context = GameContext(
    health=2.0,
    nearby_entities=["zombie"]
)
adapter.decide_action(
    observation=obs,
    goal_text="survive",
    context=low_health_context  # Auto-switches to Celeste
)
```

## Performance Optimization

### Caching

Response caching reduces latency for repeated queries:

```python
# Enable caching (default)
router = OfflineModelRouter(
    enable_caching=True,
    cache_ttl=300  # 5 minutes
)

# Check cache performance
metrics = router.get_metrics()
print(f"Cache hit rate: {metrics['cache_hit_rate']:.2%}")
```

**Cache Key Components**:
- Message content
- Temperature
- Max tokens
- Model selection

### Latency Targets

| Layer | Target Latency | Typical Range |
|-------|---------------|---------------|
| Reactive (Celeste) | <100ms | 50-100ms |
| Tactical (Nemotron) | <500ms | 200-500ms |
| Strategic (Hermes) | <1000ms | 500-1000ms |

### Optimization Tips

1. **Use caching**: Enable for repeated similar requests
2. **Adjust strategic interval**: Increase for less frequent planning
3. **Set max_tokens**: Lower values = faster responses
4. **Temperature control**: Lower temp = more deterministic, often faster

```python
# Optimized for speed
adapter = create_steve1_offline_agent(
    enable_strategic=True,
    strategic_interval=200,  # Less frequent strategic planning
)

# Use lower max_tokens for tactical decisions
router.chat_completion(
    messages=messages,
    max_tokens=64,  # Faster than 512
    temperature=0.5  # More deterministic
)
```

## Benchmarking

### Run Benchmarks

```bash
cd /home/neo/STEVE-1

# Run full test suite
pytest tests/test_offline_models.py -v

# Run benchmark tests
pytest tests/test_offline_models.py -v -m benchmark

# Run integration tests (requires running servers)
pytest tests/test_offline_models.py -v -m integration
```

### Performance Metrics

```python
# Get detailed metrics
metrics = adapter.get_metrics()

print("Adapter Stats:")
print(f"  Steps: {metrics['adapter']['total_steps']}")
print(f"  Plan Progress: {metrics['adapter']['plan_progress']}")

print("\nRouter Stats:")
print(f"  Total Requests: {metrics['router']['total_requests']}")
print(f"  Cache Hit Rate: {metrics['router']['cache_hit_rate']:.2%}")

print("\nModel Latencies:")
for model, latency in metrics['router']['average_latency'].items():
    print(f"  {model}: {latency:.3f}s")
```

### Example Output

```
Adapter Stats:
  Steps: 1000
  Plan Progress: 3/5

Router Stats:
  Total Requests: 152
  Cache Hit Rate: 34.21%

Model Latencies:
  nemotron: 0.287s
  hermes: 0.543s
  celeste: 0.078s
```

## Troubleshooting

### Server Not Running

**Error**: `RuntimeError: All models failed`

**Solution**:
```bash
# Check which servers are running
ps aux | grep llama-server

# Start missing servers
cd /home/neo/llama.cpp

# Nemotron (8083)
./bin/llama-server -m /home/neo/models/nemotron/nvidia_AceReason-Nemotron-1.1-7B-Q8_0.gguf \
    -t 12 -ngl 35 -c 32768 --port 8083 --host 0.0.0.0 --jinja &

# Hermes (8084)
./bin/llama-server -m /home/neo/models/NousResearch.DeepHermes-ToolCalling-Specialist-Atropos.Q6_K.gguf \
    -t 10 -ngl 15 -c 8192 --port 8084 --host 0.0.0.0 --jinja &
```

### High Latency

**Issue**: Responses taking too long

**Solutions**:

1. **Reduce max_tokens**:
```python
router.chat_completion(messages, max_tokens=128)  # Instead of 512
```

2. **Increase strategic interval**:
```python
adapter = create_steve1_offline_agent(strategic_interval=200)
```

3. **Disable strategic layer for simple tasks**:
```python
adapter = create_steve1_offline_agent(enable_strategic=False)
```

4. **Check GPU utilization**:
```bash
nvidia-smi  # Should show models loaded
```

### Cache Not Working

**Issue**: No cache hits

**Check**:
```python
# Verify caching is enabled
router = OfflineModelRouter(enable_caching=True)

# Check cache stats
stats = router.get_metrics()
print(f"Cache hits: {stats['cache_hits']}")
print(f"Total requests: {stats['total_requests']}")
```

**Note**: Cache requires exact match of:
- Messages (including order)
- Temperature
- Max tokens

### Import Errors

**Error**: `ModuleNotFoundError: No module named 'steve1.offline_models'`

**Solution**:
```bash
cd /home/neo/STEVE-1
pip install -e .  # Install in development mode
```

### Port Conflicts

**Error**: `Connection refused` or `Address already in use`

**Check**:
```bash
# See what's using the ports
lsof -i :8083
lsof -i :8084
lsof -i :8082

# Kill conflicting process
kill -9 <PID>
```

## Advanced Usage

### Custom Model Endpoints

```python
from steve1.offline_models.model_router import ModelEndpoint, ModelRegistry

# Add custom model
ModelRegistry.MODELS["custom"] = ModelEndpoint(
    name="custom",
    host="localhost",
    port=8085,
    specialization="custom_task",
    max_tokens=4096,
    timeout=10.0
)

# Use custom model
router = OfflineModelRouter(primary_model="custom")
```

### Multiple Adapters

```python
# Different adapters for different tasks
exploration_adapter = create_steve1_offline_agent(
    primary_model="hermes",
    strategic_interval=50
)

combat_adapter = create_steve1_offline_agent(
    primary_model="celeste",
    enable_strategic=False
)

building_adapter = create_steve1_offline_agent(
    primary_model="nemotron",
    strategic_interval=150
)
```

### Performance Monitoring

```python
from steve1.offline_models.optimization import PerformanceMonitor

monitor = PerformanceMonitor()

# In your loop
start = time.time()
response = router.chat_completion(messages)
latency = time.time() - start

monitor.record_request(
    model_name="nemotron",
    latency=latency,
    success=True
)

# Get report
report = monitor.get_report()
print(f"Average latency: {report['average_latency']:.3f}s")
print(f"Success rate: {report['success_rate']:.2%}")
print(f"Requests/sec: {report['requests_per_second']:.2f}")
```

## API Reference

See inline documentation in:
- `steve1/offline_models/model_router.py`
- `steve1/offline_models/steve1_adapter.py`
- `steve1/offline_models/optimization.py`

## Examples

See `examples/offline_model_integration.py` for:
- Basic integration
- Model comparison
- Adaptive routing demo
- Performance benchmarking

## Support

For issues or questions:
1. Check this documentation
2. Review example code
3. Run tests: `pytest tests/test_offline_models.py -v`
4. Check server logs
5. Verify model servers are running
