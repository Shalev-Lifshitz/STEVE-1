# STEVE-1 Offline Models - System Architecture

## System Overview

```
╔═══════════════════════════════════════════════════════════════════╗
║                     STEVE-1 OFFLINE SYSTEM                        ║
╚═══════════════════════════════════════════════════════════════════╝

┌─────────────────────────────────────────────────────────────────┐
│                        User/Application                         │
│                                                                 │
│  goal_text: "chop tree"                                         │
│  observation: {pov, inventory, ...}                             │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│                    STEVE-1 Agent Layer                          │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  VPT (Video Pre-Training) Model                           │  │
│  │  - Trained on Minecraft gameplay                          │  │
│  │  - 128x128 image input                                    │  │
│  │  - Action output (buttons + camera)                       │  │
│  └───────────────────────────────────────────────────────────┘  │
│                             ↓                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  MineCLIP Text Encoding                                   │  │
│  │  - Converts text goals to embeddings                      │  │
│  │  - 512-dim embedding space                                │  │
│  └───────────────────────────────────────────────────────────┘  │
│                             ↓                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  CVAE Prior                                                │  │
│  │  - Text → Visual embedding translation                    │  │
│  │  - Conditions VPT on text goals                           │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                             │
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│              STEVE1 Offline Adapter (NEW!)                      │
│  ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓  │
│  ┃  Layer 1: Strategic Planning (Hermes - Port 8084)        ┃  │
│  ┃  ───────────────────────────────────────────────────────  ┃  │
│  ┃  Frequency: Every 100 steps (configurable)               ┃  │
│  ┃  Purpose: High-level goal decomposition                  ┃  │
│  ┃  Output: Multi-step plan                                 ┃  │
│  ┃                                                           ┃  │
│  ┃  Example:                                                 ┃  │
│  ┃  Goal: "build house"                                     ┃  │
│  ┃  Plan:                                                    ┃  │
│  ┃    1. Gather wood from trees                             ┃  │
│  ┃    2. Craft wooden planks                                ┃  │
│  ┃    3. Build walls and roof                               ┃  │
│  ┃    4. Add door and windows                               ┃  │
│  ┃                                                           ┃  │
│  ┃  Latency: 500-1000ms                                     ┃  │
│  ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛  │
│                             │                                   │
│                             ↓                                   │
│  ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓  │
│  ┃  Layer 2: Tactical Planning (Nemotron - Port 8083)       ┃  │
│  ┃  ───────────────────────────────────────────────────────  ┃  │
│  ┃  Frequency: Every step                                   ┃  │
│  ┃  Purpose: Specific action planning                       ┃  │
│  ┃  Output: Single action description                       ┃  │
│  ┃                                                           ┃  │
│  ┃  Example:                                                 ┃  │
│  ┃  Current step: "Gather wood from trees"                  ┃  │
│  ┃  Actions:                                                 ┃  │
│  ┃    - "move to nearest tree"                              ┃  │
│  ┃    - "equip axe from inventory"                          ┃  │
│  ┃    - "chop tree trunk"                                   ┃  │
│  ┃    - "collect wood logs"                                 ┃  │
│  ┃                                                           ┃  │
│  ┃  Latency: 200-500ms                                      ┃  │
│  ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛  │
│                             │                                   │
│                             ↓                                   │
│  ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓  │
│  ┃  Layer 3: Reactive Response (Celeste - Port 8082)        ┃  │
│  ┃  ───────────────────────────────────────────────────────  ┃  │
│  ┃  Frequency: Emergency only                               ┃  │
│  ┃  Purpose: Fast danger response                           ┃  │
│  ┃  Output: Emergency action                                ┃  │
│  ┃                                                           ┃  │
│  ┃  Triggers:                                                ┃  │
│  ┃    - Health < 4.0                                         ┃  │
│  ┃    - Dangerous mobs nearby                               ┃  │
│  ┃      (zombie, creeper, skeleton, spider)                 ┃  │
│  ┃                                                           ┃  │
│  ┃  Example:                                                 ┃  │
│  ┃  Context: Health=2.0, Nearby=[zombie, creeper]           ┃  │
│  ┃  Action: "sprint away"                                   ┃  │
│  ┃                                                           ┃  │
│  ┃  Latency: 50-100ms                                       ┃  │
│  ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛  │
└─────────────────────────────────────────────────────────────────┘
                             │
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│                   Model Router Layer                            │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Task-Based Routing                                       │  │
│  │  ─────────────────                                        │  │
│  │  - ACTION_PLANNING  → Nemotron (8083)                     │  │
│  │  - STRATEGIC        → Hermes (8084)                       │  │
│  │  - REACTIVE         → Celeste (8082)                      │  │
│  │  - GENERAL          → Hermes (8084)                       │  │
│  └───────────────────────────────────────────────────────────┘  │
│                             │                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Response Cache                                           │  │
│  │  ──────────────                                           │  │
│  │  - LRU eviction                                           │  │
│  │  - 5-minute TTL                                           │  │
│  │  - 1000 entry max                                         │  │
│  │  - 30-50% hit rate                                        │  │
│  └───────────────────────────────────────────────────────────┘  │
│                             │                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Fallback Chain                                           │  │
│  │  ──────────────                                           │  │
│  │  Primary → Fallback 1 → Fallback 2                        │  │
│  │  Example: Nemotron → Hermes → Celeste                     │  │
│  └───────────────────────────────────────────────────────────┘  │
│                             │                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  Health Checking                                          │  │
│  │  ───────────────                                          │  │
│  │  - Before each request                                    │  │
│  │  - 2-second timeout                                       │  │
│  │  - Auto-failover                                          │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                             │
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│                   Local Model Servers                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  Nemotron    │  │   Hermes     │  │   Celeste    │          │
│  │  Port 8083   │  │  Port 8084   │  │  Port 8082   │          │
│  │──────────────│  │──────────────│  │──────────────│          │
│  │ 7B params    │  │ 8B params    │  │ 1B params    │          │
│  │ Tool calling │  │ Reasoning    │  │ Fast         │          │
│  │ Q8 quant     │  │ Q6 quant     │  │ Q8 quant     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│                                                                 │
│  llama.cpp server instances                                    │
│  - OpenAI-compatible API                                       │
│  - GPU acceleration (CUDA)                                     │
│  - Multi-threading support                                     │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

### 1. Strategic Planning Flow

```
Step N (where N % 100 == 0)
│
├─► Extract game context
│   ├─ Inventory items
│   ├─ Health/Hunger
│   ├─ Position
│   ├─ Nearby entities
│   └─ Time/Biome
│
├─► Build strategic prompt
│   "Goal: {goal_text}
│    Context: {health}, {biome}, {time}
│    Generate step-by-step plan:"
│
├─► Route to Hermes (8084)
│   ├─ Check cache (key: prompt hash)
│   ├─ If miss: call model
│   │   ├─ Health check
│   │   ├─ POST /v1/chat/completions
│   │   ├─ timeout: 15s
│   │   └─ max_tokens: 512
│   └─ Cache response (TTL: 5min)
│
├─► Parse plan text
│   "1. Gather wood from trees
│    2. Craft wooden planks
│    3. Build crafting table"
│   ↓
│   ["Gather wood from trees",
│    "Craft wooden planks",
│    "Build crafting table"]
│
└─► Update adapter state
    ├─ current_plan = parsed_steps
    ├─ current_goal = goal_text
    └─ plan_step = 0
```

### 2. Tactical Planning Flow

```
Every Step
│
├─► Get current plan step
│   plan_step[min(step, len(plan)-1)]
│
├─► Build tactical prompt
│   "Current step: {plan_step}
│    Inventory: {items}
│    Nearby: {entities}
│    Next action:"
│
├─► Route to Nemotron (8083)
│   ├─ Check cache
│   ├─ If miss: call model
│   │   ├─ Health check
│   │   ├─ POST /v1/chat/completions
│   │   ├─ timeout: 10s
│   │   └─ max_tokens: 64
│   └─ Cache response
│
├─► Extract action
│   "move to nearest tree"
│
└─► Return to agent
    action_description, metadata
```

### 3. Reactive Override Flow

```
Every Step (Emergency Check)
│
├─► Check emergency conditions
│   ├─ Health < 4.0? YES → EMERGENCY
│   ├─ Dangerous mobs nearby? YES → EMERGENCY
│   └─ Otherwise: NORMAL
│
├─► If EMERGENCY:
│   │
│   ├─► Build reactive prompt
│   │   "Health: {health}
│   │    Enemies: {nearby}"
│   │
│   ├─► Route to Celeste (8082)
│   │   ├─ Skip cache (time critical)
│   │   ├─ Call model immediately
│   │   │   ├─ timeout: 5s
│   │   │   └─ max_tokens: 16
│   │   └─ Return ASAP
│   │
│   └─► Emergency action
│       "jump" / "sprint" / "attack"
│
└─► Override tactical action
    Use reactive action instead
```

## Component Diagram

```
┌─────────────────────────────────────────────────────────┐
│                  steve1.offline_models                  │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌───────────────────────────────────────────────────┐  │
│  │  model_router.py                                  │  │
│  │  ─────────────────────────────────────────────    │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  ModelRegistry                              │  │  │
│  │  │  - MODELS: Dict[str, ModelEndpoint]         │  │  │
│  │  │  + get(name) → ModelEndpoint                │  │  │
│  │  │  + get_for_task(TaskType) → ModelEndpoint   │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  OfflineModelRouter                         │  │  │
│  │  │  - primary_model: ModelEndpoint             │  │  │
│  │  │  - fallback_chain: List[ModelEndpoint]      │  │  │
│  │  │  - _cache: Dict                             │  │  │
│  │  │  + chat_completion() → Dict                 │  │  │
│  │  │  + get_metrics() → Dict                     │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  OpenAICompatibleWrapper                    │  │  │
│  │  │  - router: OfflineModelRouter               │  │  │
│  │  │  + create() → Dict                          │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────┘  │
│                                                         │
│  ┌───────────────────────────────────────────────────┐  │
│  │  steve1_adapter.py                                │  │
│  │  ───────────────────────────────────────────────  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  GameContext (dataclass)                    │  │  │
│  │  │  - inventory: Dict[str, int]                │  │  │
│  │  │  - health: float                            │  │  │
│  │  │  - nearby_entities: List[str]               │  │  │
│  │  │  ...                                         │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  STEVE1OfflineAdapter                       │  │  │
│  │  │  - router: OfflineModelRouter               │  │  │
│  │  │  - current_plan: List[str]                  │  │  │
│  │  │  - step_count: int                          │  │  │
│  │  │  + decide_action() → (str, Dict)            │  │  │
│  │  │  + _run_strategic_planning()                │  │  │
│  │  │  + _plan_tactical_action() → str            │  │  │
│  │  │  + _get_reactive_action() → str             │  │  │
│  │  │  + _is_emergency() → bool                   │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────┘  │
│                                                         │
│  ┌───────────────────────────────────────────────────┐  │
│  │  optimization.py                                  │  │
│  │  ───────────────────────────────────────────────  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  SmartCache                                 │  │  │
│  │  │  - _cache: OrderedDict                      │  │  │
│  │  │  - max_size: int                            │  │  │
│  │  │  - ttl: int                                 │  │  │
│  │  │  + get() → Optional[Dict]                   │  │  │
│  │  │  + set()                                    │  │  │
│  │  │  + get_stats() → Dict                       │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  LatencyOptimizer                           │  │  │
│  │  │  - _latency_history: Dict                   │  │  │
│  │  │  + get_timeout(model) → float               │  │  │
│  │  │  + record_latency()                         │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  PerformanceMonitor                         │  │  │
│  │  │  - metrics: Dict                            │  │  │
│  │  │  + record_request()                         │  │  │
│  │  │  + get_report() → Dict                      │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## Sequence Diagrams

### Strategic Planning Sequence

```
User         Adapter         Router          Cache          Hermes
 │              │               │               │              │
 │ decide()     │               │               │              │
 ├─────────────>│               │               │              │
 │              │ Need          │               │              │
 │              │ strategic?    │               │              │
 │              │ (step % 100)  │               │              │
 │              │               │               │              │
 │              │ Build prompt  │               │              │
 │              │               │               │              │
 │              │ chat()        │               │              │
 │              ├──────────────>│               │              │
 │              │               │ get()         │              │
 │              │               ├──────────────>│              │
 │              │               │ MISS          │              │
 │              │               │<──────────────│              │
 │              │               │               │              │
 │              │               │ health_check  │              │
 │              │               ├──────────────────────────────>│
 │              │               │ OK            │              │
 │              │               │<──────────────────────────────│
 │              │               │               │              │
 │              │               │ POST /v1/chat/completions    │
 │              │               ├──────────────────────────────>│
 │              │               │ {plan text}   │              │
 │              │               │<──────────────────────────────│
 │              │               │               │              │
 │              │               │ set()         │              │
 │              │               ├──────────────>│              │
 │              │ response      │               │              │
 │              │<──────────────│               │              │
 │              │               │               │              │
 │              │ Parse plan    │               │              │
 │              │ Update state  │               │              │
 │ action, meta │               │               │              │
 │<─────────────│               │               │              │
```

### Emergency Response Sequence

```
User         Adapter         Router          Celeste
 │              │               │               │
 │ decide()     │               │               │
 ├─────────────>│               │               │
 │              │ Check         │               │
 │              │ emergency     │               │
 │              │ health < 4.0? │               │
 │              │ YES!          │               │
 │              │               │               │
 │              │ chat()        │               │
 │              │ REACTIVE      │               │
 │              ├──────────────>│               │
 │              │               │ health_check  │
 │              │               ├──────────────>│
 │              │               │ OK            │
 │              │               │<──────────────│
 │              │               │               │
 │              │               │ POST /v1/...  │
 │              │               │ max_tokens: 16│
 │              │               ├──────────────>│
 │              │               │ "sprint away" │
 │              │               │<──────────────│
 │              │               │ (50-100ms)    │
 │              │ response      │               │
 │              │<──────────────│               │
 │ "sprint away"│               │               │
 │<─────────────│               │               │
 │              │               │               │
```

## Performance Characteristics

### Latency Distribution

```
Reactive Layer (Celeste)
┌────────────────────────────────────────────────────┐
│ 0ms                  50ms                  100ms   │
│  └─────────────────────┴─────────────────────┘     │
│         ████████████████████████████               │
│         ^                          ^               │
│        p50                        p95              │
└────────────────────────────────────────────────────┘

Tactical Layer (Nemotron)
┌────────────────────────────────────────────────────┐
│ 0ms        200ms           400ms           600ms   │
│  └───────────┴──────────────┴──────────────┘       │
│         ████████████████████                        │
│         ^                  ^                        │
│        p50                p95                       │
└────────────────────────────────────────────────────┘

Strategic Layer (Hermes)
┌────────────────────────────────────────────────────┐
│ 0ms     400ms      800ms      1200ms     1600ms    │
│  └────────┴──────────┴──────────┴──────────┘       │
│         ████████████████                            │
│         ^              ^                            │
│        p50            p95                           │
└────────────────────────────────────────────────────┘
```

### Cache Performance

```
Request Flow with Caching

Without Cache:
┌───────┐ 10ms  ┌────────┐ 300ms  ┌───────┐
│Request├──────>│ Router ├───────>│ Model │
└───────┘       └────────┘         └───┬───┘
                                       │
                                       │ 300ms
                                       ↓
                                  ┌────────┐
                                  │Response│
                                  └────────┘
Total: ~310ms

With Cache Hit:
┌───────┐ 10ms  ┌────────┐
│Request├──────>│ Router │
└───────┘       └───┬────┘
                    │ <1ms (cache lookup)
                    ↓
               ┌────────┐
               │Response│
               └────────┘
Total: ~11ms (28x faster!)
```

## Configuration Layers

```
╔═══════════════════════════════════════════════════╗
║          Configuration Hierarchy                  ║
╚═══════════════════════════════════════════════════╝

Priority (highest to lowest):

1. Runtime Arguments
   ┌────────────────────────────────────────┐
   │ adapter = create_steve1_offline_agent( │
   │     primary_model="hermes",            │
   │     strategic_interval=50              │
   │ )                                      │
   └────────────────────────────────────────┘

2. Environment Variables
   ┌────────────────────────────────────────┐
   │ export OFFLINE_MODELS_PRIMARY=nemotron │
   │ export OFFLINE_MODELS_CACHE_TTL=300    │
   └────────────────────────────────────────┘

3. Config File (offline_models.yaml)
   ┌────────────────────────────────────────┐
   │ adapter:                               │
   │   enable_strategic: true               │
   │   strategic_interval: 100              │
   │ router:                                │
   │   primary_model: nemotron              │
   └────────────────────────────────────────┘

4. Code Defaults
   ┌────────────────────────────────────────┐
   │ class OfflineModelRouter:              │
   │     def __init__(                      │
   │         self,                          │
   │         primary_model="nemotron",      │
   │         ...                            │
   └────────────────────────────────────────┘
```

## Monitoring & Observability

```
╔═══════════════════════════════════════════════════╗
║           Metrics Collection Points               ║
╚═══════════════════════════════════════════════════╝

Request Level:
├─ Start time
├─ Model selection
├─ Cache hit/miss
├─ Request latency
├─ Success/failure
└─ Error details

Adapter Level:
├─ Total steps
├─ Strategic planning count
├─ Emergency activation count
├─ Plan completion rate
└─ Layer usage distribution

Router Level:
├─ Requests per model
├─ Average latency per model
├─ Failover frequency
├─ Cache hit rate
└─ Timeout occurrences

System Level:
├─ Model health status
├─ Memory usage
├─ Cache size
└─ Uptime
```

---

This architecture provides a **robust, scalable, and performant** solution for offline model integration with STEVE-1, enabling fully local operation with intelligent multi-model routing and comprehensive optimization.
