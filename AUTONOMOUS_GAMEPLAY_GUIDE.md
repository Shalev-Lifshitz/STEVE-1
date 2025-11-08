# STEVE-1 Autonomous Gameplay & Mega Sanctuary Builder

Complete autonomous Minecraft gameplay system that plays the entire game from spawn to building a massive sanctuary.

## 🎮 Overview

This system enables STEVE-1 to:
- ✅ **Play the entire game autonomously** from initial spawn to endgame
- ✅ **Progress through all tiers**: Wood → Stone → Iron → Diamond
- ✅ **Gather resources** automatically with intelligent planning
- ✅ **Build a mega sanctuary** with multiple rooms, towers, and detailed architecture
- ✅ **Manage survival** including health, hunger, and safety
- ✅ **Adapt to game state** with hierarchical planning

## 🚀 Quick Start

### Run Full Autonomous Gameplay

```bash
# Play entire game + build mega sanctuary
python run_autonomous_gameplay.py --mode full

# Build only the mega sanctuary (assumes resources available)
python run_autonomous_gameplay.py --mode sanctuary-only --sanctuary-size large

# Limit total steps
python run_autonomous_gameplay.py --mode full --max-steps 10000
```

### Modes

1. **Full Mode** (`--mode full`)
   - Complete gameplay from spawn to mega sanctuary
   - Includes all survival progression phases
   - Builds complete mega sanctuary at the end
   - Takes 1-3 hours depending on settings

2. **Sanctuary Only** (`--mode sanctuary-only`)
   - Only builds the mega sanctuary
   - Skips survival progression
   - Assumes resources are available
   - Useful for testing building system

3. **Progression Only** (`--mode progression-only`)
   - Survival progression without sanctuary building
   - Wood → Stone → Iron → Diamond
   - Coming soon

## 📋 Gameplay Phases

The autonomous system progresses through these phases:

### Phase 1: Initial Spawn
- Orient in the world
- Locate basic resources (trees, open areas)
- Scan surroundings for dangers

### Phase 2: Wood Gathering
- Chop trees and collect 20+ wood logs
- Gather fundamental building material
- **Prompts**: `"chop down the tree and collect wood"`, `"pick up all wood logs"`

### Phase 3: Basic Tools
- Craft crafting table
- Craft wooden pickaxe and axe
- Enable stone mining
- **Prompts**: `"craft crafting table from planks"`, `"craft wooden pickaxe"`

### Phase 4: Stone Age
- Mine 30+ cobblestone
- Craft stone tools (pickaxe, axe, sword)
- Craft furnace for smelting
- **Prompts**: `"mine stone blocks with pickaxe"`, `"craft stone pickaxe"`

### Phase 5: Shelter Building
- Build basic 7x7 shelter
- Create walls and roof
- Place crafting table and furnace inside
- **Prompts**: `"build 5-block walls in a square"`, `"build a 7x7 roof"`

### Phase 6: Iron Age
- Mine coal for fuel (10+ coal)
- Mine iron ore (15+ ore)
- Smelt iron in furnace
- Craft iron tools
- **Prompts**: `"mine iron ore with stone pickaxe"`, `"smelt iron ore in furnace"`

### Phase 7: Advanced Building Preparation
- Mass resource gathering
- Collect 200+ wood logs
- Collect 500+ cobblestone
- Prepare for mega construction

### Phase 8: Mega Sanctuary Construction
- 14 detailed building phases (see below)
- Foundation → Walls → Towers → Interior → Roof
- Creates massive multi-room structure
- **10+ rooms, 4 towers, detailed architecture**

## 🏰 Mega Sanctuary Architecture

### Sanctuary Sizes

- **Small**: 20x20, 10 block walls, 15 block towers
- **Medium**: 30x30, 12 block walls, 20 block towers (default)
- **Large**: 40x40, 15 block walls, 25 block towers
- **Massive**: 50x50, 18 block walls, 30 block towers

### Building Phases

1. **Foundation** (30x30 stone platform)
2. **Outer Walls** (12 blocks high, cobblestone)
3. **Corner Towers** (4 towers, 20 blocks high each)
   - Northwest Tower
   - Northeast Tower
   - Southwest Tower
   - Southeast Tower
4. **Main Entrance** (Grand archway with pillars)
5. **Interior Flooring** (Wooden plank floor)
6. **Central Hall** (Main hallway with decorative pillars)
7. **Crafting Wing** (8x8 dedicated crafting area)
8. **Storage Wing** (8x10 organized storage)
9. **Living Quarters** (6x8 bedroom chambers)
10. **Armory** (6x6 weapon storage)
11. **Roof Structure** (Complete coverage)
12. **Battlements** (Defensive parapets)
13. **Lighting System** (Torches throughout)
14. **Decorations** (Aesthetic finishing touches)

### Material Requirements (Medium Sanctuary)

```
Cobblestone:    1,500 blocks
Stone:            600 blocks
Planks:           600 blocks
Wood:             150 blocks
Stone Bricks:     150 blocks
Torches:           80 units
```

## 🎯 Extended Prompt Library

The system includes 200+ prompts across 20 categories:

### Resource Gathering
- **Wood Gathering**: 8 prompts for chopping trees
- **Stone Gathering**: 8 prompts for mining stone
- **Coal Gathering**: 7 prompts for mining coal
- **Iron Gathering**: 7 prompts for mining iron
- **Diamond Gathering**: 6 prompts for diamonds
- **Food Gathering**: 8 prompts for hunting/farming

### Crafting & Tools
- **Basic Crafting**: 8 prompts for fundamental crafting
- **Tool Crafting**: 12 prompts for all tool tiers
- **Advanced Crafting**: 9 prompts for furnaces, chests, etc.

### Building
- **Simple Structures**: 8 prompts for platforms, walls, pillars
- **Shelter Building**: 8 prompts for basic shelters
- **Roof Building**: 7 prompts for roofs
- **Complex Structures**: 7 prompts for large builds

### Movement & Combat
- **Exploration**: 9 prompts for movement
- **Navigation**: 8 prompts for directional travel
- **Observation**: 11 prompts for scanning
- **Combat**: 7 prompts for fighting
- **Safety**: 7 prompts for escaping danger

### Advanced
- **Farming**: 7 prompts for agriculture
- **Mining**: 8 prompts for underground mining

## 📊 Usage Examples

### Example 1: Full Autonomous Gameplay

```python
from run_autonomous_gameplay import AutonomousGameplayRunner

# Create runner
runner = AutonomousGameplayRunner(
    cond_scale=6.0,
    max_steps_per_task=500,
    save_videos=True
)

# Run complete autonomous gameplay
result = runner.run_full_autonomous_gameplay(max_total_steps=20000)

print(f"Completed {len(result['completed_tasks'])} tasks")
print(f"Final phase: {result['final_state']['phase']}")
print(f"Sanctuary progress: {result['final_state']['sanctuary_progress']}")
```

### Example 2: Build Mega Sanctuary

```python
from steve1.world_builder.mega_sanctuary import MegaSanctuaryArchitect

# Create architect
architect = MegaSanctuaryArchitect(
    width=30,
    length=30,
    wall_height=12,
    tower_height=20
)

# Get complete build sequence
phases = architect.generate_full_build_sequence()

# Get all prompts
all_prompts = architect.get_all_prompts()

print(f"Total phases: {len(phases)}")
print(f"Total prompts: {len(all_prompts)}")

# Get estimates
estimates = architect.get_total_estimates()
print(f"Estimated time: {estimates['estimated_time_minutes']:.1f} minutes")
```

### Example 3: Custom Progression

```python
from steve1.world_builder.autonomous_gameplay import (
    AutonomousGameplayOrchestrator,
    GamePhase
)

# Create orchestrator
orchestrator = AutonomousGameplayOrchestrator()

# Get tasks for specific phase
while orchestrator.game_state.current_phase != GamePhase.IRON_AGE:
    task = orchestrator.get_next_task()
    if task:
        print(f"Task: {task.name}")
        print(f"Prompts: {task.prompts}")
        orchestrator.complete_current_task()
```

### Example 4: Extended Prompt Library

```python
from steve1.world_builder.extended_prompts import ExtendedPromptLibrary

library = ExtendedPromptLibrary()

# Get prompts by category
wood_prompts = library.get_category("wood_gathering")
crafting_prompts = library.get_category("basic_crafting")

# Get prompts by game phase
early_game = library.get_prompts_by_phase("early")
mid_game = library.get_prompts_by_phase("mid")
late_game = library.get_prompts_by_phase("late")

# Get all prompts
all_prompts = library.get_all_prompts()

# Get statistics
stats = library.get_library_stats()
print(f"Total prompts: {stats['total_prompts']}")
```

## 🔧 Configuration

### Conditioning Scale

Controls how strongly the agent follows prompts:

```python
cond_scale = 3.0   # Weak guidance
cond_scale = 6.0   # Balanced (recommended)
cond_scale = 10.0  # Strong guidance
```

### Task Steps

```python
max_steps_per_task = 300   # Quick tasks
max_steps_per_task = 500   # Balanced (recommended)
max_steps_per_task = 1000  # Complex tasks
```

### Video Saving

```python
# Enable video recording
runner = AutonomousGameplayRunner(save_videos=True)

# Videos saved to: data/autonomous_gameplay_videos/
```

## 📁 File Structure

```
steve1/world_builder/
├── autonomous_gameplay.py    # Main orchestrator & game phases
├── mega_sanctuary.py          # Sanctuary architecture system
├── extended_prompts.py        # 200+ prompt library
├── prompt_generator.py        # Template-based generation
├── world_builder.py           # High-level build API
├── hierarchical_controller.py # Multi-layer planning
├── state_monitor.py           # Game state tracking
└── progress_tracker.py        # Task tracking

run_autonomous_gameplay.py     # Main execution script
```

## 🎮 Command Line Usage

```bash
# Full autonomous gameplay
python run_autonomous_gameplay.py --mode full

# Medium sanctuary (30x30)
python run_autonomous_gameplay.py --mode sanctuary-only --sanctuary-size medium

# Large sanctuary (40x40)
python run_autonomous_gameplay.py --mode sanctuary-only --sanctuary-size large

# Massive sanctuary (50x50)
python run_autonomous_gameplay.py --mode sanctuary-only --sanctuary-size massive

# Limit total steps
python run_autonomous_gameplay.py --mode full --max-steps 15000

# Disable video saving
python run_autonomous_gameplay.py --mode full --no-videos
```

## 📈 Performance

### Expected Execution Times

- **Full Autonomous Gameplay**: 1-3 hours (20,000 steps)
- **Mega Sanctuary (Medium)**: 45-60 minutes
- **Mega Sanctuary (Large)**: 1-1.5 hours
- **Mega Sanctuary (Massive)**: 2-3 hours

### Resource Usage

- **GPU Memory**: ~6-8 GB (with VPT + STEVE-1)
- **Disk Space**: ~500 MB per hour (video storage)
- **CPU**: Moderate (environment simulation)

## 🐛 Troubleshooting

### Agent Not Following Prompts

- Increase `cond_scale` to 8.0 or 10.0
- Check that models are loaded correctly
- Verify prompt is STEVE-1 compatible (<100 chars)

### Tasks Timing Out

- Increase `max_steps_per_task`
- Reduce `sanctuary_size`
- Check environment is not stuck

### Low Frame Rate

- Reduce video resolution
- Disable video saving with `--no-videos`
- Use smaller sanctuary size

### Out of Memory

- Reduce batch size in model loading
- Close other GPU applications
- Use smaller VPT model

## 🔬 Technical Details

### Game State Tracking

The system tracks:
- **Resources**: Wood, stone, iron, diamonds, food
- **Tools**: All tool tiers and types
- **Structures**: Shelter status, sanctuary progress
- **Vitals**: Health, hunger, safety status
- **Progression**: Current phase, resource tier

### Hierarchical Control

Three-layer decision making:
1. **Strategic Layer** (Hermes): Long-term planning
2. **Tactical Layer** (Nemotron): Action planning
3. **Reactive Layer** (Celeste): Emergency responses

### Prompt Generation

- Template-based with parameter substitution
- Keyword detection for action classification
- Context-aware generation
- STEVE-1 compatibility validation

## 📚 Related Documentation

- **STEVE1_PROMPT_SYSTEM_ANALYSIS.md**: Complete architecture analysis
- **PROMPT_SYSTEM_QUICK_REFERENCE.md**: Quick reference guide
- **README.md**: Main STEVE-1 documentation

## 🎯 Future Enhancements

- [ ] Multi-agent coordination for faster building
- [ ] Advanced resource optimization
- [ ] Nether exploration and progression
- [ ] End dimension completion
- [ ] Redstone contraptions
- [ ] Automated farming systems
- [ ] Village building and management
- [ ] Creative mode mega builds

## 📝 License

See main STEVE-1 repository license.

## 🙏 Acknowledgments

Built on top of STEVE-1 foundation by Lifelong Minecraft team.

---

**Last Updated**: November 8, 2025
**Version**: 1.0
**Status**: Production Ready
