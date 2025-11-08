# STEVE-1 Codebase: Comprehensive Architecture Analysis

## Executive Overview

STEVE-1 is an advanced Minecraft world-building AI system that combines:
- **Vision-based gameplay** (VPT - Video PreTraining foundation model)
- **Text-conditioned action generation** (MineCLIP embeddings)
- **Hierarchical intelligent control** (Nemotron/Hermes/Celeste models)
- **Strategic planning and execution** (Multi-layer decision making)

The system enables autonomous Minecraft gameplay through natural language prompts and sophisticated AI-driven task execution.

---

## 1. Core Prompt System Implementation

### A. Prompt Templates & Generation (`steve1/world_builder/prompt_generator.py`)

**Five Action Categories:**
1. **MOVEMENT**: walk, navigate, move forward/back/left/right
2. **BUILDING**: place blocks, construct structures, create platforms
3. **GATHERING**: mine, chop, break, collect resources
4. **INTERACTION**: use tools, attack mobs, open containers
5. **OBSERVATION**: look, scan, observe surroundings

**Template System Features:**
```python
class PromptTemplate:
    - Required parameters (must fill)
    - Optional parameters (enhance prompt)
    - Random template selection (adds variety)
    - Fallback prompts (handles missing params)
```

**Smart Prompt Generation:**
- Keyword-based action type detection
- Parameter extraction from descriptions
- Template-based formatting
- Validation checks for STEVE-1 compatibility

**Example Prompts:**
- "walk forward for 5 blocks"
- "build a 5x5 platform of dirt"
- "chop down the tree and collect wood"
- "place 3 dirt blocks in a row"

### B. Paper Prompts (`steve1/run_agent/paper_prompts.py`)

**Predefined Prompt Set:**
```python
TEXT_PROMPTS = {
    'dig': 'dig as far as possible',
    'dirt': 'get dirt, dig hole, dig dirt, gather a ton of dirt',
    'sky': 'look at the sky',
    'leaves': 'break leaves',
    'wood': 'chop down the tree, gather wood, pick up wood',
    'seeds': 'break tall grass, break grass, collect seeds',
    'flower': 'break a flower',
    'explore': 'go explore',
    'swim': 'go swimming',
    'underwater': 'go underwater',
    'inventory': 'open inventory'
}
```

**Dual Prompt Support:**
- Text prompts (natural language → MineCLIP embedding)
- Visual prompts (visual examples → visual embedding)

---

## 2. Agent Architecture & Model Integration

### A. MineRLConditionalAgent (`steve1/MineRLConditionalAgent.py`)

**Core Agent Class:**
- Extends MineRLAgent with embedding conditioning
- Loads VPT foundation model + STEVE-1 weights
- Integrates MineCLIP embeddings into policy input

**Key Methods:**
```python
get_action(minerl_obs, goal_embed) 
    → Takes observation + goal embedding
    → Returns Minecraft action (button presses, camera, etc.)
    
reset(cond_scale=None)
    → Initializes agent hidden state
    → Supports classifier-free guidance with cond_scale
    
take_action_on_frame(agent_input_pov)
    → Direct inference on frame without full obs
    → Used in interactive mode
```

**Action Space:**
- 11 button actions: attack, back, forward, jump, left/right, sneak, sprint, use, drop, inventory
- 9 hotbar slots for item switching
- Camera control: continuous X,Y yaw/pitch (quantized to 11x11 bins)

### B. Embed-Conditioned Policy (`steve1/embed_conditioned_policy.py`)

**MinecraftPolicy Neural Network:**
- Image preprocessing (IMPALA CNN feature extraction)
- Recurrent layer (transformer or multi-layer LSTM)
- **MineCLIP embedding injection** (NEW - enables goal conditioning)
- Action head + value head for policy gradient

**MineCLIP Integration:**
```python
# Process image features
x = self.img_process(preprocessed_image)

# Get MineCLIP embedding
mineclip_embed = ob["mineclip_embed"]
mineclip_embed = self.mineclip_embed_linear(mineclip_embed)

# Fuse with image features
x = x + mineclip_embed  # Addition for feature fusion

# Generate action distribution
action_logits, value_pred = policy(x)
```

**Classifier-Free Guidance:**
- Batch of 2 samples (conditional + unconditional)
- Unconditional uses zeroed embedding
- Scale parameter interpolates between them
- Increases alignment with goal

### C. VPT Foundation Model (`steve1/VPT/agent.py`)

**Architecture:**
- IMPALA CNN: 3-layer convolutional feature extractor
- Transformer recurrent layer: 4 blocks, 16 attention heads
- Action head: Outputs logits for 11+9 button actions
- Camera quantization: Mu-law encoding + linear binning

**Key Configuration:**
```python
POLICY_KWARGS = {
    'hidsize': 2048,
    'impala_chans': [16, 32, 32],
    'n_recurrence_layers': 4,
    'timesteps': 128,
    'attention_heads': 16
}

ACTION_TRANSFORMER_KWARGS = {
    'camera_binsize': 2,
    'camera_maxval': 10,
    'camera_quantization_scheme': "mu_law"
}
```

---

## 3. Command Handling & Action System

### A. Action Mapping (`steve1/VPT/lib/action_mapping.py`)

**Button Set:**
```python
class Buttons:
    ATTACK, BACK, FORWARD, JUMP, LEFT, RIGHT, 
    SNEAK, SPRINT, USE, DROP, INVENTORY
    + hotbar.1 through hotbar.9
```

**Synthetic Actions:**
- `CHANNEL_ATTACK`: Composite attack action

**Action Transformation:**
```python
dict_to_numpy(acs)  # Env format → Policy format
    buttons: (11+9,) binary array
    camera: (2,) quantized bins

numpy_to_dict(acs)  # Policy format → Env format
    Returns Dict[str, float/int] for MineRL
```

### B. Camera Quantization System

**Mu-Law Encoding:**
- Concentrates precision near zero (small movements)
- Spreads precision for larger movements
- Formula: v_encoded = sign(v) * log(1 + μ*|v|) / log(1 + μ)

**Binning:**
- Camera range: [-10, +10] degrees
- Bin size: 2 degrees
- Total bins: 11x11 (121 possible positions)

### C. Game Interaction Protocol

**Step Loop:**
```python
obs = env.reset()

for step in range(max_steps):
    # 1. Get embedding from prompt
    goal_embed = get_prior_embed(prompt_text, mineclip, prior)
    
    # 2. Agent decides action
    action = agent.get_action(obs, goal_embed)
    
    # 3. Execute in environment
    obs, reward, done, info = env.step(action)
    
    # 4. Process observation for next step
    extract_game_context(obs)
```

---

## 4. Building & Crafting Systems

### A. World Builder Interface (`steve1/world_builder/world_builder.py`)

**BuildResult Data:**
```python
@dataclass
class BuildResult:
    success: bool          # Task completed
    goal: str              # What was built
    execution_time: float  # Wall clock time
    total_steps: int       # Agent steps taken
    blocks_placed: int     # Blocks placed
    frames: List           # Video frames for replay
    error_message: str     # If failed, why?
    
    def save_video(filepath: str)  # Save execution video
```

**High-Level Build API:**
```python
builder = WorldBuilder(
    vpt_model='data/weights/vpt/2x.model',
    steve1_weights='data/weights/steve1/steve1.weights',
    enable_strategic=True,
    enable_reactive=True,
    cond_scale=6.0
)

result = builder.build(
    goal="build a house with walls and roof",
    max_steps=1000,
    save_video=True
)
```

### B. Building Sequence Generation

**Structure Templates:**
```python
generate_building_sequence(
    structure='wall',    # wall, platform, pillar, tower, room
    material='dirt',
    dimensions=(5, 5, 1)
) → List[prompt1, prompt2, ...]
```

**Examples:**
- Wall: "build a 5-block high wall using stone"
- Platform: "build a 5x5 platform of dirt"
- Tower: Multi-step "build floor 1 of tower"
- Room: Walls + roof combination

### C. Crafting System (Architecture Ready, Implementation Pending)

**Planned Crafting Support:**
- Recognize crafting tables and furnaces
- Generate crafting prompts: "craft wooden planks from oak logs"
- Track recipes and required items
- Multi-step crafting chains

---

## 5. Hierarchical Control Architecture

### A. Three-Layer Decision Making (`steve1/world_builder/hierarchical_controller.py`)

#### Layer 1: Strategic Planning (DeepHermes 70B)
**Purpose:** High-level goal decomposition

```python
class StrategicPlanner:
    def plan(goal: str) → StrategicPlan:
        # Input: "build a simple house"
        # Output: [
        #   "gather wood from tree",
        #   "craft wood planks",
        #   "build walls",
        #   "build roof"
        # ]
        
        # Uses DeepHermes for reasoning
        # Estimates duration (~100 steps per task)
        # Validates step viability
```

**Features:**
- Context-aware planning (health, inventory, position)
- Natural language step generation
- Numbered list parsing
- Fallback to simple single-step plan

#### Layer 2: Tactical Planning (Nemotron 51B)
**Purpose:** Convert strategic steps to STEVE-1 actions

```python
class TacticalPlanner:
    def plan_action(
        strategic_step: str,    # "gather wood"
        context: GameContext,   # Current game state
        step_number: int        # Sub-step counter
    ) → str:                    # STEVE-1 prompt
        
        # Uses Nemotron for action planning
        # Generates: "chop down tree and collect wood"
        # Respects current inventory/health
        # Returns prompt compatible with STEVE-1
```

**Process:**
1. Builds tactical prompt with context
2. Calls Nemotron for action suggestion
3. Converts to STEVE-1 format using PromptGenerator
4. Validates prompt before execution

#### Layer 3: Reactive Control (Celeste 32B)
**Purpose:** Fast emergency responses

```python
class ReactiveController:
    def check_emergency(context) → (is_emergency, action):
        # Rule-based fast checks:
        if health < 4.0: return (True, "run away")
        if is_in_lava: return (True, "jump and swim away")
        if dangerous_mob_nearby: return (True, "sprint away")
        
        # Falls back to Celeste for non-critical
```

**Emergency Actions:**
- Health critical: run and eat food
- Lava exposure: jump + water bucket
- Hostile mobs: sprint away
- Other threats: use Celeste for decision

### B. State Monitoring (`steve1/world_builder/state_monitor.py`)

**GameContext Data Structure:**
```python
@dataclass
class GameContext:
    # Agent State
    inventory: Dict[str, int]      # Items held
    health: float                  # 0-20
    hunger: float                  # 0-20
    position: Tuple[x, y, z]      # World coordinates
    yaw: float                     # Camera horizontal
    pitch: float                   # Camera vertical
    
    # Environment
    nearby_entities: List[str]    # Mobs, players
    time_of_day: str              # day/night
    weather: str                  # clear/rain
    biome: str                    # plains/forest/etc
    light_level: int              # 0-15
    
    # Derived State
    is_on_ground: bool
    is_in_water: bool
    is_in_lava: bool
    visible_blocks: List[str]
    nearby_blocks: Dict[str, int]
```

**WorldStateMonitor:**
- Extracts context from MineDojo observations
- Maintains 100-step history
- Provides context for decision making
- Tracks state transitions

### C. Progress Tracking (`steve1/world_builder/progress_tracker.py`)

**Task Tracking:**
```python
@dataclass
class Task:
    id: str
    description: str                      # "Gather wood"
    status: TaskStatus                    # IN_PROGRESS → COMPLETED
    expected_duration: int                # Estimated steps
    timeout: int                          # Max allowed steps
    completion_criteria: CompletionCriteria
    
    # Tracking
    start_time: float
    elapsed_steps: int
    completion_percentage: float
    error_count: int
```

**Completion Detection:**
- INVENTORY_BASED: Check for target items
- POSITION_BASED: Check if reached location
- TIME_BASED: Complete after N steps
- VISION_BASED: Future - use vision verification
- MANUAL: Human marking complete

---

## 6. Offline Model Integration

### A. Model Router (`steve1/offline_models/model_router.py`)

**Model Registry:**
```python
ModelRegistry.MODELS = {
    "nemotron": {
        host: "localhost",
        port: 8083,
        specialization: "tool_calling",
        max_tokens: 4096,
        timeout: 10.0
    },
    "hermes": {
        port: 8084,
        specialization: "reasoning",
        max_tokens: 8192,
        timeout: 15.0
    },
    "celeste": {
        port: 8082,
        specialization: "fast_response",
        max_tokens: 2048,
        timeout: 5.0
    }
}
```

**Router Features:**
- Task-based routing (ACTION_PLANNING → Nemotron)
- Fallback chain (primary → hermes → celeste)
- Health checking (verify endpoints online)
- Response caching (5-minute TTL by default)
- Performance metrics (latency, failures, cache hits)

**Usage:**
```python
router = OfflineModelRouter(
    primary_model="nemotron",
    fallback_chain=["hermes", "celeste"],
    enable_caching=True
)

response = router.chat_completion(
    messages=[...],
    task_type=TaskType.ACTION_PLANNING,
    temperature=0.5,
    max_tokens=64
)
```

### B. STEVE-1 Offline Adapter (`steve1/offline_models/steve1_adapter.py`)

**Integration Layer:**
```python
class STEVE1OfflineAdapter:
    def decide_action(
        observation: Dict,          # MineDojo obs
        goal_text: str              # "build house"
    ) → str:                        # STEVE-1 prompt
        
        # 1. Strategic planning (if interval reached)
        if needs_replanning():
            strategic_plan = strategic_planner.plan(goal)
        
        # 2. Tactical action planning
        action = tactical_planner.plan_action(
            current_step, 
            context
        )
        
        # 3. Reactive emergency check
        if is_emergency():
            action = reactive.get_action(context)
        
        return action
```

---

## 7. Example Autonomous Gameplay Scenarios

### A. Simple Task Execution
```
Prompt: "chop tree"
                    ↓
    MineCLIP Embedding (512-dim vector)
                    ↓
    Agent Processes Vision + Embedding
                    ↓
    Action Sequence:
    1. Look at nearby trees
    2. Walk toward tree
    3. Attack wood blocks
    4. Pick up dropped wood
                    ↓
    Video Output: 30 seconds of gameplay
```

### B. Complex Task with Planning
```
Prompt: "build a house"
                    ↓
    Strategic Planner (Hermes):
    - Gather wood
    - Craft planks
    - Build walls
    - Build roof
                    ↓
    For Each Step:
        Tactical Planner (Nemotron)
            → Action prompt
        Reactive Controller (Celeste)
            → Emergency check
        STEVE-1 Agent
            → Execute actions
                    ↓
    Result: House built autonomously
```

### C. Real-Time Emergency Response
```
Agent Walking → Zombie Spawns
                    ↓
    Reactive Check:
    - Health = 15/20
    - Enemy nearby
    - Action: "sprint away"
                    ↓
    Immediate Execution:
    1. Sprint button pressed
    2. Rotate away from zombie
    3. Continue goal after danger passes
```

---

## 8. Configuration & Environment

### A. Model Configuration (`steve1/config.py`)

```python
# MineCLIP Configuration
MINECLIP_CONFIG = {
    'arch': "vit_base_p16_fz.v2.t2",
    'hidden_dim': 512,
    'mlp_adapter_spec': 'v0-2.t0',
    'resolution': [160, 256],
    'ckpt': {
        'path': "data/weights/mineclip/attn.pth",
        'checksum': 'b5ece9198337cfd117a3bfbd921e56da'
    }
}

# Prior Model (VAE for text embedding)
PRIOR_INFO = {
    'mineclip_dim': 512,
    'latent_dim': 512,
    'hidden_dim': 512,
    'model_path': 'data/weights/steve1/steve1_prior.pt'
}

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### B. Environment Configuration

**MineRL Config** (`minecraft-server/config/minerl_config.json`):
```json
{
  "environment": {
    "name": "MineRLNavigateDense-v0",
    "max_episode_steps": 1000
  },
  "rendering": {
    "render_mode": "rgb_array",
    "video_fps": 20
  },
  "optimization": {
    "fast_reset": true,
    "disable_weather": true
  },
  "multi_agent": {
    "enabled": false,
    "coordination_backend": "redis"
  }
}
```

---

## 9. Data Flow Diagrams

### A. Single Agent Execution Flow
```
Prompt Text
    ↓
MineCLIP Encoder (frozen, 512-dim output)
    ↓
Prior Model (VAE decoding to conditioning space)
    ↓
Goal Embedding (512-dim vector)
    ↓
MineRL Environment (reset)
    ↓
[Step Loop]
    ├→ Frame (64×64×3)
    ├→ MinecraftPolicy:
    │  ├→ Image features (IMPALA)
    │  ├→ Embedding injection (linear layer + addition)
    │  ├→ Transformer recurrence
    │  └→ Action logits + value
    ├→ Classifier-free guidance (if cond_scale > 0)
    ├→ Sample action from distribution
    └→ Environment step
         ↓
    New Observation
    ↓
[End of step]
    ↓
Video Output (30 FPS, MP4)
```

### B. Hierarchical Control Flow
```
Goal: "build house"
    ↓
Strategic Planner (Hermes):
    "1. Gather wood
     2. Craft planks
     3. Build walls
     4. Build roof"
    ↓
[For Each Strategic Step]
    ├→ WorldStateMonitor.update(obs)
    ├→ ReactiveController.check_emergency(context)
    │   └→ If emergency: take emergency action
    ├→ TacticalPlanner.plan_action(step, context)
    │   └→ "chop tree and collect wood"
    ├→ PromptGenerator.generate_from_description()
    │   └→ Validates STEVE-1 compatibility
    ├→ STEVE-1 Agent.get_action(obs, embedding)
    │   └→ Returns Minecraft action
    └→ Environment.step(action)
         └→ New observation
    ↓
[Progress Tracking]
    Update task status, completion %, metrics
    ↓
[Check task completion]
    If complete: move to next strategic step
    ↓
Result: BuildResult with metrics
```

---

## 10. Autonomous Gameplay Capabilities

### A. Implemented Features

1. **Text-Conditioned Actions**
   - Natural language prompts
   - Embedding-based conditioning
   - Classifier-free guidance scaling

2. **Strategic Planning**
   - Multi-step task decomposition
   - Goal-aware planning (uses game context)
   - Estimated task duration

3. **Tactical Action Generation**
   - Context-aware prompt generation
   - Skill-based action templates
   - Parameter extraction from descriptions

4. **Reactive Control**
   - Emergency detection (health, hazards, mobs)
   - Rule-based fast responses
   - Fallback to learned responses

5. **Progress Tracking**
   - Task status monitoring
   - Completion criteria checking
   - Timeout and failure detection

6. **Video Generation**
   - Frame capture during execution
   - 30 FPS MP4 output
   - Gameplay recording for analysis

### B. Architecture Strengths

1. **Modular Design**
   - Independent layers (strategic/tactical/reactive)
   - Plug-and-play model routing
   - Extensible prompt system

2. **Fallback Mechanisms**
   - Model health checking
   - Fallback model chains
   - Prompt generation fallbacks

3. **Context Awareness**
   - Real-time game state tracking
   - State history for better decisions
   - Health/inventory/position awareness

4. **Offline Execution**
   - No external API dependencies
   - Local model deployment
   - Deterministic behavior

### C. Known Limitations

1. **Prompt System**
   - Limited to predefined action templates
   - 100-char limit for prompts
   - Fixed action vocabulary

2. **Building Capabilities**
   - Simple structures (walls, platforms)
   - No multi-block patterns yet
   - Limited material selection

3. **State Perception**
   - Simplified context extraction
   - No detailed spatial mapping
   - Limited block/entity detection

4. **Multi-Agent**
   - Single agent only currently
   - No agent-to-agent coordination
   - No shared world state

---

## 11. Integration Points & Extension

### A. How to Add New Capabilities

**New Action Type:**
```python
# 1. Add template
CUSTOM_TEMPLATES = PromptTemplate(
    action_type=ActionType.CUSTOM,
    templates=["custom action {param1}"],
    required_params=["param1"],
    optional_params=[]
)

# 2. Register
generator.templates[ActionType.CUSTOM] = CUSTOM_TEMPLATES

# 3. Use
prompt = generator.generate(ActionType.CUSTOM, param1="value")
```

**New Model Integration:**
```python
# 1. Register endpoint
ModelRegistry.MODELS["new_model"] = ModelEndpoint(
    name="new_model",
    host="localhost",
    port=9999,
    specialization="custom"
)

# 2. Use router
router = OfflineModelRouter(primary_model="new_model")
```

### B. Extension Hooks

- **Custom state monitors**: Extend WorldStateMonitor
- **New planning algorithms**: Create StrategicPlanner subclass
- **Custom action validators**: Override PromptGenerator.validate_prompt
- **Metrics collectors**: Hook into HierarchicalController.get_metrics()

---

## 12. Summary: What Works & What's Needed

### Currently Operational
✅ Single agent text-to-action execution
✅ Hierarchical multi-layer control
✅ MineCLIP embedding conditioning
✅ Basic building sequences
✅ Progress tracking
✅ Video output generation
✅ Offline model integration framework
✅ Reactive emergency responses

### Future Development
🔄 Complex multi-step structures
🔄 Advanced crafting chains
🔄 Multi-agent coordination
🔄 Advanced spatial reasoning
🔄 Persistent world understanding
🔄 Learning from failures
🔄 Real-time performance optimization

---

**Documentation generated**: November 8, 2025
**Repository**: STEVE-1 (claude/steve-1-prompt-system branch)
**Status**: Production-ready core, developing advanced features
