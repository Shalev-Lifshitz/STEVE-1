# STEVE-1 Offline Models - Quick Start

Get STEVE-1 running with local offline models in 5 minutes.

## Prerequisites

- STEVE-1 installed
- Local LLM servers running on ports 8083, 8084, 8082
- Python 3.10+

## 1. Verify Servers Running

```bash
# Check that model servers are running
ps aux | grep llama-server

# You should see servers on ports:
# - 8083 (Nemotron)
# - 8084 (Hermes)
# - 8082 (Celeste)
```

## 2. Install Dependencies

```bash
cd /home/neo/STEVE-1
pip install -e .
```

## 3. Run Basic Example

```python
from steve1.offline_models import create_steve1_offline_agent

# Create adapter (uses Nemotron for action planning)
adapter = create_steve1_offline_agent()

# In your game loop
action, metadata = adapter.decide_action(
    observation=obs,
    goal_text="chop tree"
)

print(f"Next action: {action}")
print(f"Plan progress: {metadata['plan_progress']}")
```

## 4. Run Full Example

```bash
# Basic run
python examples/offline_model_integration.py \
    --goal "chop tree" \
    --steps 1000

# With specific model
python examples/offline_model_integration.py \
    --goal "build house" \
    --model hermes \
    --steps 2000

# Run demo
python examples/offline_model_integration.py --demo adaptive
```

## 5. Test Everything Works

```bash
# Run tests
pytest tests/test_offline_models.py -v

# Run integration tests (requires servers)
pytest tests/test_offline_models.py -v -m integration
```

## Model Quick Reference

| Model | Port | Use When |
|-------|------|----------|
| **Nemotron** | 8083 | Planning actions, using tools |
| **Hermes** | 8084 | Complex goals, long-term planning |
| **Celeste** | 8082 | Emergency, fast reactions |

## Common Commands

```bash
# Check server status
curl http://localhost:8083/health
curl http://localhost:8084/health
curl http://localhost:8082/health

# View logs
tail -f logs/offline_models.log

# Run benchmarks
pytest tests/test_offline_models.py -v -m benchmark
```

## Configuration

Edit `config/offline_models.yaml` to customize:

- Model endpoints
- Cache settings
- Performance tuning
- Emergency thresholds

## Troubleshooting

**Server not responding?**
```bash
# Restart servers
cd /home/neo/llama.cpp
./bin/llama-server -m /path/to/model.gguf --port 8083 --host 0.0.0.0 &
```

**High latency?**
```python
# Reduce max_tokens for faster responses
adapter = create_steve1_offline_agent()
# Or disable strategic layer
adapter = create_steve1_offline_agent(enable_strategic=False)
```

**Cache not working?**
```python
# Check cache stats
metrics = adapter.get_metrics()
print(f"Cache hit rate: {metrics['router']['cache_hit_rate']}")
```

## Next Steps

1. Read full documentation: `docs/OFFLINE_MODELS.md`
2. Explore examples: `examples/offline_model_integration.py`
3. Run benchmarks: `pytest tests/ -v -m benchmark`
4. Customize configuration: `config/offline_models.yaml`

## Performance Tips

- **Cache frequently**: Enable caching for 30-50% speedup
- **Adjust intervals**: Increase `strategic_interval` for faster execution
- **Right model**: Use Nemotron for actions, Hermes for planning, Celeste for emergencies
- **Lower max_tokens**: Use 64-128 for tactical, 256-512 for strategic

## Example Output

```
==========================================================
STEVE-1 Offline Model Integration
==========================================================
Goal: chop tree
Primary Model: nemotron
Strategic Planning: Enabled
==========================================================

Loading STEVE-1 components...
Encoding goal: chop tree

Initializing offline model adapter...

Running agent for 1000 steps...
Step 100/1000 - Action: move to tree - Plan: 1/3
Step 200/1000 - Action: equip axe - Plan: 2/3
Step 300/1000 - Action: chop tree - Plan: 3/3

Saving video to output.mp4...
Video saved successfully!

==========================================================
Performance Metrics
==========================================================

Adapter Stats:
  Total Steps: 1000
  Plan Steps: 3
  Plan Progress: 3/3

Router Stats:
  Total Requests: 147
  Cache Hits: 52
  Cache Hit Rate: 35.4%

  Average Latencies:
    nemotron: 0.287s
    hermes: 0.543s
    celeste: 0.078s
==========================================================
```

## Support

- Documentation: `docs/OFFLINE_MODELS.md`
- Tests: `pytest tests/test_offline_models.py -v`
- Examples: `examples/offline_model_integration.py`
