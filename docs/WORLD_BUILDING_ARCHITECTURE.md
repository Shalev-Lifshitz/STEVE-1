# STEVE-1 Advanced World-Building Architecture

## Executive Summary

This document describes the hierarchical control architecture that enables STEVE-1 to execute complex world-building tasks in Minecraft through natural language commands. The system integrates offline language models with STEVE-1's existing VPT+MineCLIP capabilities to achieve:

- **Complex Task Execution**: Transform high-level goals ("build a house") into coordinated sequences of low-level actions
- **Multi-Agent Coordination**: Enable multiple STEVE-1 agents to collaborate on large-scale building projects
- **Intelligent Error Recovery**: Detect and recover from execution failures autonomously
- **Scalable Complexity**: Handle increasingly sophisticated structures through hierarchical decomposition

## System Architecture

### Overview

```mermaid
graph TB
    subgraph "Input Layer"
        NL[Natural Language Goal]
        WS[World State Observation]
    end

    subgraph "Strategic Layer - DeepHermes 70B"
        SP[Strategic Planner]
        TD[Task Decomposer]
        GS[Goal Selector]
    end

    subgraph "Tactical Layer - Nemotron ACE Reason"
        TP[Tactical Planner]
        PG[Prompt Generator]
        EC[Error Checker]
    end

    subgraph "Execution Layer - STEVE-1"
        MC[MineCLIP Encoder]
        PR[Prior Model]
        VPT[VPT Policy]
    end

    subgraph "Reactive Layer - Celeste 32B"
        RA[Reactive Adjuster]
        ER[Emergency Response]
    end

    subgraph "Environment"
        MD[MineDojo Environment]
        OBS[Observation Feedback]
    end

    NL --> SP
    WS --> SP
    SP --> TD
    TD --> GS
    GS --> TP
    TP --> PG
    PG --> EC
    EC --> MC
    MC --> PR
    PR --> VPT
    VPT --> MD
    MD --> OBS
    OBS --> RA
    OBS --> EC
    RA --> ER
    ER --> VPT
```

### Layer Descriptions

#### 1. Strategic Layer (DeepHermes 70B - Port 8084)

**Purpose**: Long-term planning and goal decomposition

**Responsibilities**:
- Parse natural language goals into structured plans
- Decompose complex tasks into ordered sequences of sub-tasks
- Estimate resource requirements and prerequisites
- Generate multi-step execution strategies
- Re-plan when major obstacles are encountered

**Example Transformation**:
```
Input: "Build a simple house with walls and a door"
Output:
1. Find flat terrain for building site
2. Collect 64 wood planks
3. Build 4 walls (5 blocks high)
4. Create door opening in one wall
5. Place door
6. Build flat roof
```

**Update Frequency**: Every 100 steps or on goal change/major failure

#### 2. Tactical Layer (Nemotron ACE Reason - Port 8083)

**Purpose**: Step-by-step action planning and prompt generation

**Responsibilities**:
- Convert strategic sub-tasks into STEVE-1-compatible prompts
- Monitor execution progress and verify completion
- Detect execution failures and request corrections
- Generate context-aware action descriptions
- Coordinate spatial positioning for building tasks

**Example Transformation**:
```
Strategic Step: "Build 4 walls (5 blocks high)"
Tactical Breakdown:
1. "walk to corner position, place wood plank"
2. "move right, place wood plank"
3. "move right, place wood plank"
4. "jump and place wood plank above previous block"
...
```

**Update Frequency**: Every 5-20 steps depending on task complexity

#### 3. Execution Layer (STEVE-1)

**Purpose**: Low-level Minecraft action execution

**Components**:
- **MineCLIP**: Encodes text prompts into semantic embeddings
- **Prior Model**: Generates latent codes from MineCLIP embeddings
- **VPT Policy**: Executes Minecraft actions from latent codes

**Capabilities**:
- Movement (forward, back, left, right, jump)
- Camera control (look up, down, left, right)
- Block interactions (break, place, use)
- Inventory management (select hotbar items)

**Update Frequency**: Every game tick (20 ticks/second)

#### 4. Reactive Layer (Celeste 32B - Port 8086)

**Purpose**: Fast emergency responses and real-time adjustments

**Responsibilities**:
- Detect dangerous situations (low health, hostile mobs)
- Provide immediate survival responses
- Handle unexpected obstacles
- Quick course corrections

**Example Scenarios**:
- Health < 4.0 → "run away from danger"
- Creeper nearby → "sprint and jump away"
- Falling → "place water bucket"

**Update Frequency**: Real-time evaluation every step

## Data Flow

### Complete Execution Cycle

```mermaid
sequenceDiagram
    participant User
    participant Strategic
    participant Tactical
    participant STEVE1
    participant MineDojo
    participant Reactive

    User->>Strategic: "Build a small platform"
    Strategic->>Strategic: Generate high-level plan
    Strategic->>Tactical: Step 1: "Find flat area"
    Tactical->>Tactical: Generate action prompt
    Tactical->>STEVE1: "walk forward looking for flat ground"
    STEVE1->>MineDojo: Execute movement actions
    MineDojo->>STEVE1: Observation (POV, position)
    STEVE1->>Reactive: Check for emergencies
    Reactive->>Reactive: No threats detected
    Reactive->>Tactical: Continue current plan
    Tactical->>Strategic: Step 1 complete
    Strategic->>Tactical: Step 2: "Collect blocks"
    Note over Strategic,Tactical: Cycle repeats for each step
```

## Integration Points

### 1. Prompt Generation System

**Location**: `/home/neo/STEVE-1/steve1/world_builder/prompt_generator.py`

**Purpose**: Convert tactical plans into STEVE-1-compatible text prompts

**Key Features**:
- Template-based prompt construction
- Context-aware phrasing
- Action vocabulary aligned with STEVE-1 training data
- Spatial reasoning for building tasks

**Example Templates**:
```python
MOVEMENT_TEMPLATES = [
    "walk {direction} for {distance} blocks",
    "move {direction} while looking {look_direction}",
    "navigate to position {x} {y} {z}"
]

BUILDING_TEMPLATES = [
    "place {block_type} at current position",
    "build a {structure_type} using {material}",
    "create a {width}x{height} wall of {block_type}"
]

GATHERING_TEMPLATES = [
    "chop down the tree and collect wood",
    "mine {block_type} blocks",
    "break and collect {count} {material}"
]
```

### 2. World State Monitor

**Location**: `/home/neo/STEVE-1/steve1/world_builder/state_monitor.py`

**Purpose**: Track agent state and environment context

**Tracked Information**:
- Inventory contents and quantities
- Current position (x, y, z)
- Health and hunger levels
- Nearby entities (mobs, animals)
- Time of day and weather
- Biome information
- Block types in view

**State Update Cycle**:
```python
class WorldStateMonitor:
    def update(self, observation: Dict) -> GameContext:
        # Extract from MineDojo observation
        inventory = self._parse_inventory(observation)
        health = observation.get('life_stats', {}).get('life', 20.0)
        position = observation.get('location_stats', {}).get('pos', (0, 0, 0))

        # Create context object
        return GameContext(
            inventory=inventory,
            health=health,
            position=position,
            nearby_entities=self._detect_entities(observation),
            time_of_day=self._get_time(observation),
            biome=self._get_biome(observation)
        )
```

### 3. Task Progress Tracker

**Location**: `/home/neo/STEVE-1/steve1/world_builder/progress_tracker.py`

**Purpose**: Monitor execution progress and detect completion

**Capabilities**:
- Track completion percentage for each sub-task
- Detect stuck states (no progress for N steps)
- Validate task completion through vision
- Maintain execution history for debugging

**Completion Detection Methods**:
- **Inventory-based**: Check for items collected
- **Vision-based**: Use MineCLIP to verify structures built
- **Position-based**: Verify agent reached target location
- **Time-based**: Task completed within expected duration

## Multi-Agent Coordination

### Architecture

```mermaid
graph TB
    subgraph "Orchestrator"
        CO[Central Coordinator]
        TA[Task Allocator]
        SC[Spatial Coordinator]
    end

    subgraph "Agent 1"
        A1S[Strategic Layer]
        A1T[Tactical Layer]
        A1E[STEVE-1 Execution]
    end

    subgraph "Agent 2"
        A2S[Strategic Layer]
        A2T[Tactical Layer]
        A2E[STEVE-1 Execution]
    end

    subgraph "Agent N"
        ANS[Strategic Layer]
        ANT[Tactical Layer]
        ANE[STEVE-1 Execution]
    end

    CO --> TA
    TA --> SC
    SC --> A1S
    SC --> A2S
    SC --> ANS
    A1E --> CO
    A2E --> CO
    ANE --> CO
```

### Coordination Strategies

#### 1. Spatial Division

**Method**: Divide building area into non-overlapping zones

```python
def allocate_zones(building_area: BoundingBox, num_agents: int) -> List[Zone]:
    """
    Divide building area into zones for each agent

    Example: 16x16 platform with 4 agents
    - Agent 1: (0,0) to (8,8)
    - Agent 2: (8,0) to (16,8)
    - Agent 3: (0,8) to (8,16)
    - Agent 4: (8,8) to (16,16)
    """
    pass
```

#### 2. Task-Based Allocation

**Method**: Assign different tasks to different agents

```python
def allocate_tasks(task_list: List[Task], agents: List[Agent]) -> Dict[Agent, List[Task]]:
    """
    Example: Building a house
    - Agent 1: Gather wood (64 planks)
    - Agent 2: Gather stone (32 blocks)
    - Agent 3: Build walls
    - Agent 4: Build roof
    """
    pass
```

#### 3. Collision Avoidance

**Method**: Maintain minimum distance between agents

```python
class CollisionAvoidance:
    MIN_DISTANCE = 3.0  # blocks

    def check_collision(self, agent_positions: List[Tuple[float, float, float]]) -> bool:
        """Check if any agents are too close"""
        pass

    def adjust_paths(self, agents: List[Agent]) -> None:
        """Modify agent paths to avoid collisions"""
        pass
```

#### 4. Resource Sharing

**Method**: Coordinate access to shared resources (blocks, tools)

```python
class ResourceCoordinator:
    def request_resource(self, agent_id: str, resource: str, quantity: int) -> bool:
        """Request exclusive access to resource"""
        pass

    def release_resource(self, agent_id: str, resource: str) -> None:
        """Release resource for other agents"""
        pass
```

## Building Task Vocabulary

### Simple Actions (1-10 steps)

| Task | Description | Example Prompt |
|------|-------------|----------------|
| Place Block | Place single block at current position | "place dirt block" |
| Break Block | Break block in view | "break the wood block" |
| Walk Line | Walk in straight line | "walk forward for 5 blocks" |
| Look Direction | Change camera angle | "look at the sky" |
| Jump Up | Jump and place block below | "jump and place block beneath" |

### Medium Actions (10-50 steps)

| Task | Description | Example Prompt |
|------|-------------|----------------|
| Build Wall | Create vertical wall structure | "build 5-block high wall of stone" |
| Build Platform | Create horizontal flat surface | "build 5x5 platform of wood planks" |
| Gather Material | Collect specific resource | "chop trees and collect 32 wood" |
| Build Pillar | Create vertical column | "build 10-block high pillar" |
| Clear Area | Remove blocks from area | "clear 3x3 area of grass" |

### Complex Actions (50-500 steps)

| Task | Description | Example Prompt |
|------|-------------|----------------|
| Build Room | Create enclosed space with walls | "build 5x5x5 room with stone walls" |
| Build House | Create basic house structure | "build simple house with door and roof" |
| Build Bridge | Create path over gap/water | "build bridge across the river" |
| Build Tower | Create tall multi-level structure | "build 20-block tower with floors" |
| Build Farm | Create crop growing area | "build wheat farm with water" |

## Error Recovery System

### Error Detection

```python
class ErrorDetector:
    def detect_errors(self, context: GameContext, plan: ExecutionPlan) -> List[Error]:
        """
        Detect execution errors:
        1. Stuck state: No position change for 20 steps
        2. Wrong material: Inventory doesn't match expected
        3. Obstacle encountered: Cannot reach target position
        4. Health emergency: Health < 4.0
        5. Task timeout: Exceeds expected duration
        """
        pass
```

### Recovery Strategies

```python
class ErrorRecovery:
    STRATEGIES = {
        ErrorType.STUCK: [
            "jump to overcome obstacle",
            "turn and find alternative path",
            "break block in way"
        ],
        ErrorType.WRONG_MATERIAL: [
            "go collect correct material",
            "substitute with available material",
            "request help from another agent"
        ],
        ErrorType.OBSTACLE: [
            "navigate around obstacle",
            "break through obstacle",
            "mark obstacle and replan"
        ],
        ErrorType.HEALTH_LOW: [
            "retreat to safe area",
            "eat food to restore health",
            "avoid hostile mobs"
        ]
    }
```

## Performance Optimization

### 1. Prompt Caching

Cache frequently used prompts to reduce model inference time:

```python
class PromptCache:
    def __init__(self, max_size: int = 1000, ttl: int = 300):
        self.cache = LRUCache(max_size)
        self.ttl = ttl

    def get_or_generate(self, task: Task, context: GameContext) -> str:
        cache_key = self._generate_key(task, context)
        if cache_key in self.cache:
            return self.cache[cache_key]

        prompt = self._generate_prompt(task, context)
        self.cache[cache_key] = prompt
        return prompt
```

### 2. Batch Processing

Process multiple agent decisions in parallel:

```python
async def process_agent_batch(agents: List[Agent]) -> List[Action]:
    """Process multiple agents concurrently"""
    tasks = [agent.decide_action_async() for agent in agents]
    return await asyncio.gather(*tasks)
```

### 3. Model Warmup

Pre-warm model endpoints to reduce first-request latency:

```python
def warmup_models():
    """Send warmup requests to all model endpoints"""
    for model in ["nemotron", "hermes", "celeste"]:
        warmup_prompt = [{"role": "user", "content": "test"}]
        router.chat_completion(warmup_prompt, task_type=TaskType.GENERAL)
```

## Configuration

### System Configuration

```yaml
# /home/neo/STEVE-1/config/world_builder.yaml

strategic_layer:
  model: hermes
  port: 8084
  enabled: true
  planning_interval: 100  # steps between strategic replanning
  max_plan_steps: 10
  temperature: 0.7

tactical_layer:
  model: nemotron
  port: 8083
  enabled: true
  action_interval: 10  # steps between tactical updates
  temperature: 0.5
  enable_error_detection: true
  retry_on_failure: 3

reactive_layer:
  model: celeste
  port: 8086
  enabled: true
  emergency_threshold:
    health: 4.0
    hunger: 2.0
  dangerous_entities:
    - zombie
    - skeleton
    - creeper
    - spider
  temperature: 0.3

execution_layer:
  vpt_model: data/weights/vpt/2x.model
  steve1_weights: data/weights/steve1/steve1.weights
  prior_weights: data/weights/steve1/steve1_prior.pt
  cond_scale: 6.0
  gameplay_length: 1000

multi_agent:
  enabled: false
  max_agents: 4
  coordination_mode: spatial_division  # spatial_division, task_based, hybrid
  collision_avoidance:
    enabled: true
    min_distance: 3.0
  resource_sharing:
    enabled: true

performance:
  prompt_cache:
    enabled: true
    max_size: 1000
    ttl: 300
  batch_processing:
    enabled: true
    batch_size: 4
  model_warmup: true

logging:
  level: INFO
  log_dir: logs/world_builder
  save_videos: true
  save_trajectories: true
```

## Testing Strategy

### Unit Tests

Test individual components in isolation:

```python
def test_prompt_generator():
    """Test prompt generation from tactical plans"""
    generator = PromptGenerator()
    task = Task(type="build_wall", params={"height": 5, "material": "stone"})
    prompt = generator.generate(task)
    assert "stone" in prompt.lower()
    assert "wall" in prompt.lower()

def test_error_detector():
    """Test error detection logic"""
    detector = ErrorDetector()
    context = GameContext(health=2.0, ...)  # Low health
    errors = detector.detect_errors(context, current_plan)
    assert ErrorType.HEALTH_LOW in [e.type for e in errors]
```

### Integration Tests

Test layer interactions:

```python
def test_strategic_to_tactical():
    """Test strategic plan decomposition into tactical actions"""
    strategic = StrategicPlanner()
    tactical = TacticalPlanner()

    plan = strategic.plan("build a 5x5 platform")
    assert len(plan.steps) > 0

    first_action = tactical.plan_action(plan.steps[0])
    assert first_action is not None
```

### End-to-End Tests

Test complete execution cycles:

```python
def test_simple_building_task():
    """Test building a simple 3x3 platform"""
    world_builder = WorldBuilder()
    result = world_builder.execute("build a 3x3 platform of dirt")

    assert result.success
    assert result.blocks_placed >= 9
    assert result.execution_time < 120  # 2 minutes
```

## Deployment

### System Requirements

- **GPU**: NVIDIA RTX 5070 or better (sm_120 support)
- **RAM**: 16GB minimum, 32GB recommended
- **VRAM**: 12GB minimum for offline models
- **Storage**: 50GB for model weights and data
- **OS**: Ubuntu 20.04+ or WSL2

### Launch Sequence

```bash
# 1. Start offline model servers
./steve1/offline_models/scripts/start_all_models.sh

# 2. Verify model health
python deploy/health_check.py --check-models

# 3. Start world builder system
python steve1/world_builder/launcher.py --config config/world_builder.yaml

# 4. (Optional) Start multi-agent coordinator
python steve1/world_builder/multi_agent_coordinator.py --agents 4
```

## Monitoring & Metrics

### Key Metrics

1. **Task Success Rate**: % of tasks completed successfully
2. **Average Task Duration**: Time from start to completion
3. **Error Recovery Rate**: % of errors recovered autonomously
4. **Model Response Latency**: Inference time per model
5. **Cache Hit Rate**: % of cached prompt retrievals
6. **Actions per Task**: Efficiency metric for task completion

### Monitoring Dashboard

Real-time metrics available at:
- Strategic Layer: http://localhost:8084/metrics
- Tactical Layer: http://localhost:8083/metrics
- World Builder: http://localhost:9000/dashboard

## Future Enhancements

### Phase 2: Advanced Features

1. **Visual Goal Specification**: Accept images as building references
2. **Structure Templates**: Pre-defined templates for common structures
3. **Material Optimization**: Automatically choose best available materials
4. **Redstone Circuits**: Support for functional redstone components
5. **Terrain Adaptation**: Adapt building plans to terrain features

### Phase 3: Collaborative Building

1. **Human-Agent Collaboration**: Allow human players to work with agents
2. **Natural Language Feedback**: Accept corrections during execution
3. **Learning from Demonstration**: Improve from human demonstrations
4. **Blueprint Import**: Load structures from Minecraft schematics

### Phase 4: Creative Building

1. **Architectural Styles**: Support different building styles (modern, medieval, etc.)
2. **Interior Decoration**: Furnish interiors automatically
3. **Landscape Design**: Terrain modification and landscaping
4. **City Planning**: Large-scale urban development

## References

- **STEVE-1 Paper**: "See, Plan, Predict: BEhavioural Foundation Models for Minecraft" (Lifshitz et al., 2023)
- **VPT Paper**: "Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos" (Baker et al., 2022)
- **MineCLIP Paper**: "MineCLIP: Contrastive Learning for Minecraft Gameplay" (Fan et al., 2022)
- **MineDojo Paper**: "MineDojo: Building Open-Ended Embodied Agents with Internet-Scale Knowledge" (Fan et al., 2022)

## Conclusion

This hierarchical architecture enables STEVE-1 to execute complex world-building tasks through intelligent decomposition and coordination. By integrating offline language models for planning and reasoning with STEVE-1's proven execution capabilities, the system achieves both autonomous sophistication and practical reliability.

The modular design allows for incremental deployment, starting with simple single-agent tasks and scaling to complex multi-agent collaborative building projects.
