"""
Autonomous Gameplay System for STEVE-1

Complete autonomous Minecraft gameplay system that handles:
- Full survival progression (wood → stone → iron → diamond)
- Resource gathering and management
- Mega sanctuary construction
- Health, hunger, and safety management
- Strategic goal pursuit with adaptive planning
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import time

logger = logging.getLogger(__name__)


class GamePhase(Enum):
    """Phases of autonomous gameplay"""
    INITIAL_SPAWN = "initial_spawn"
    WOOD_GATHERING = "wood_gathering"
    BASIC_TOOLS = "basic_tools"
    STONE_AGE = "stone_age"
    SHELTER_BUILDING = "shelter_building"
    IRON_AGE = "iron_age"
    ADVANCED_BUILDING = "advanced_building"
    MEGA_SANCTUARY = "mega_sanctuary"
    ENDGAME = "endgame"


class ResourceTier(Enum):
    """Resource tier progression"""
    WOOD = "wood"
    STONE = "stone"
    IRON = "iron"
    DIAMOND = "diamond"
    NETHERITE = "netherite"


@dataclass
class GameState:
    """Current game state tracking"""
    # Progression
    current_phase: GamePhase = GamePhase.INITIAL_SPAWN
    resource_tier: ResourceTier = ResourceTier.WOOD

    # Resources (estimated counts)
    wood_logs: int = 0
    planks: int = 0
    sticks: int = 0
    cobblestone: int = 0
    coal: int = 0
    iron_ore: int = 0
    iron_ingots: int = 0
    diamonds: int = 0
    food_count: int = 0

    # Crafted items
    has_crafting_table: bool = False
    has_furnace: bool = False
    has_bed: bool = False

    # Tools
    has_wooden_pickaxe: bool = False
    has_stone_pickaxe: bool = False
    has_iron_pickaxe: bool = False
    has_diamond_pickaxe: bool = False
    has_axe: bool = False
    has_sword: bool = False
    has_shovel: bool = False

    # Shelter
    has_basic_shelter: bool = False
    has_mega_sanctuary: bool = False
    sanctuary_progress: float = 0.0

    # Status
    health: float = 20.0
    hunger: float = 20.0
    is_night: bool = False
    is_safe: bool = True

    # Tracking
    total_steps: int = 0
    phase_steps: int = 0


@dataclass
class AutonomousTask:
    """A task in the autonomous gameplay sequence"""
    name: str
    description: str
    prompts: List[str]
    estimated_steps: int
    completion_check: str  # How to verify completion
    prerequisites: List[str] = field(default_factory=list)
    updates_state: Dict = field(default_factory=dict)  # State updates on completion


class AutonomousGameplayOrchestrator:
    """
    Orchestrates full autonomous Minecraft gameplay

    Manages progression from initial spawn through building a mega sanctuary,
    with adaptive planning based on game state.
    """

    def __init__(self):
        """Initialize autonomous gameplay orchestrator"""
        self.game_state = GameState()
        self.task_queue: List[AutonomousTask] = []
        self.completed_tasks: List[str] = []
        self.current_task: Optional[AutonomousTask] = None

        logger.info("Autonomous Gameplay Orchestrator initialized")

    def get_next_task(self) -> Optional[AutonomousTask]:
        """
        Determine next task based on current game state

        Returns:
            Next task to execute, or None if complete
        """
        phase = self.game_state.current_phase

        # Phase-based task selection
        if phase == GamePhase.INITIAL_SPAWN:
            return self._get_initial_spawn_task()
        elif phase == GamePhase.WOOD_GATHERING:
            return self._get_wood_gathering_task()
        elif phase == GamePhase.BASIC_TOOLS:
            return self._get_basic_tools_task()
        elif phase == GamePhase.STONE_AGE:
            return self._get_stone_age_task()
        elif phase == GamePhase.SHELTER_BUILDING:
            return self._get_shelter_building_task()
        elif phase == GamePhase.IRON_AGE:
            return self._get_iron_age_task()
        elif phase == GamePhase.ADVANCED_BUILDING:
            return self._get_advanced_building_task()
        elif phase == GamePhase.MEGA_SANCTUARY:
            return self._get_mega_sanctuary_task()
        elif phase == GamePhase.ENDGAME:
            logger.info("All gameplay phases complete!")
            return None

        return None

    def _get_initial_spawn_task(self) -> AutonomousTask:
        """Initial spawn tasks - orient and gather basic resources"""
        if not self.game_state.has_crafting_table:
            return AutonomousTask(
                name="initial_orientation",
                description="Orient self and locate trees",
                prompts=[
                    "look around",
                    "scan the area for trees",
                    "walk forward while looking for oak trees",
                ],
                estimated_steps=50,
                completion_check="visual_scan",
                updates_state={}
            )
        else:
            self._advance_phase(GamePhase.WOOD_GATHERING)
            return self.get_next_task()

    def _get_wood_gathering_task(self) -> AutonomousTask:
        """Gather wood for tools and crafting"""
        if self.game_state.wood_logs < 20:
            return AutonomousTask(
                name="gather_wood",
                description="Chop trees and collect wood",
                prompts=[
                    "look at the nearest tree",
                    "walk to the tree",
                    "chop down the tree and collect wood",
                    "pick up all wood logs",
                    "chop down the tree, gather wood, pick up wood",
                ],
                estimated_steps=200,
                completion_check="inventory_wood>=20",
                updates_state={"wood_logs": 20}
            )
        else:
            self._advance_phase(GamePhase.BASIC_TOOLS)
            return self.get_next_task()

    def _get_basic_tools_task(self) -> AutonomousTask:
        """Craft basic tools"""
        if not self.game_state.has_crafting_table:
            return AutonomousTask(
                name="craft_crafting_table",
                description="Craft a crafting table",
                prompts=[
                    "open inventory",
                    "craft planks from wood logs",
                    "craft crafting table from planks",
                    "place crafting table on ground",
                ],
                estimated_steps=100,
                completion_check="has_crafting_table",
                updates_state={
                    "has_crafting_table": True,
                    "planks": 8,
                }
            )
        elif not self.game_state.has_wooden_pickaxe:
            return AutonomousTask(
                name="craft_wooden_pickaxe",
                description="Craft wooden tools",
                prompts=[
                    "craft wooden planks from logs",
                    "craft sticks from planks",
                    "use crafting table",
                    "craft wooden pickaxe from planks and sticks",
                ],
                estimated_steps=100,
                completion_check="has_wooden_pickaxe",
                updates_state={
                    "has_wooden_pickaxe": True,
                    "has_axe": True,
                }
            )
        else:
            self._advance_phase(GamePhase.STONE_AGE)
            return self.get_next_task()

    def _get_stone_age_task(self) -> AutonomousTask:
        """Progress to stone tools"""
        if self.game_state.cobblestone < 30:
            return AutonomousTask(
                name="gather_cobblestone",
                description="Mine cobblestone for stone tools",
                prompts=[
                    "look at the ground",
                    "look for stone blocks",
                    "mine stone blocks with pickaxe",
                    "break stone blocks, collect cobblestone",
                    "gather cobblestone",
                ],
                estimated_steps=300,
                completion_check="inventory_cobblestone>=30",
                updates_state={"cobblestone": 30}
            )
        elif not self.game_state.has_stone_pickaxe:
            return AutonomousTask(
                name="craft_stone_tools",
                description="Craft stone tools",
                prompts=[
                    "use crafting table",
                    "craft stone pickaxe from cobblestone and sticks",
                    "craft stone axe from cobblestone and sticks",
                    "craft stone sword from cobblestone and sticks",
                ],
                estimated_steps=150,
                completion_check="has_stone_pickaxe",
                updates_state={
                    "has_stone_pickaxe": True,
                    "has_axe": True,
                    "has_sword": True,
                    "resource_tier": ResourceTier.STONE,
                }
            )
        elif not self.game_state.has_furnace:
            return AutonomousTask(
                name="craft_furnace",
                description="Craft furnace for smelting",
                prompts=[
                    "use crafting table",
                    "craft furnace from cobblestone",
                    "place furnace next to crafting table",
                ],
                estimated_steps=100,
                completion_check="has_furnace",
                updates_state={"has_furnace": True}
            )
        else:
            self._advance_phase(GamePhase.SHELTER_BUILDING)
            return self.get_next_task()

    def _get_shelter_building_task(self) -> AutonomousTask:
        """Build basic shelter"""
        if not self.game_state.has_basic_shelter:
            return AutonomousTask(
                name="build_basic_shelter",
                description="Build a basic shelter for safety",
                prompts=[
                    "gather dirt by breaking dirt blocks",
                    "build a 5-block high wall using dirt",
                    "build walls in a 7x7 square of dirt",
                    "build a 7x7 roof of dirt",
                    "place crafting table inside shelter",
                    "place furnace inside shelter",
                ],
                estimated_steps=400,
                completion_check="has_basic_shelter",
                updates_state={"has_basic_shelter": True}
            )
        else:
            self._advance_phase(GamePhase.IRON_AGE)
            return self.get_next_task()

    def _get_iron_age_task(self) -> AutonomousTask:
        """Progress to iron tools"""
        if self.game_state.coal < 10:
            return AutonomousTask(
                name="gather_coal",
                description="Mine coal for fuel",
                prompts=[
                    "look for coal ore in stone",
                    "mine coal ore with pickaxe",
                    "collect coal",
                    "gather coal from caves",
                ],
                estimated_steps=250,
                completion_check="inventory_coal>=10",
                updates_state={"coal": 10}
            )
        elif self.game_state.iron_ore < 15:
            return AutonomousTask(
                name="gather_iron_ore",
                description="Mine iron ore",
                prompts=[
                    "look for iron ore underground",
                    "mine iron ore with stone pickaxe",
                    "collect iron ore",
                    "gather iron ore",
                ],
                estimated_steps=400,
                completion_check="inventory_iron_ore>=15",
                updates_state={"iron_ore": 15}
            )
        elif self.game_state.iron_ingots < 15:
            return AutonomousTask(
                name="smelt_iron",
                description="Smelt iron ore into ingots",
                prompts=[
                    "use furnace",
                    "place iron ore in furnace",
                    "place coal in furnace as fuel",
                    "wait for iron to smelt",
                    "collect iron ingots from furnace",
                ],
                estimated_steps=200,
                completion_check="inventory_iron_ingots>=15",
                updates_state={"iron_ingots": 15}
            )
        elif not self.game_state.has_iron_pickaxe:
            return AutonomousTask(
                name="craft_iron_tools",
                description="Craft iron tools",
                prompts=[
                    "use crafting table",
                    "craft iron pickaxe from iron ingots and sticks",
                    "craft iron axe from iron ingots and sticks",
                    "craft iron sword from iron ingots and sticks",
                    "craft iron shovel from iron ingots and sticks",
                ],
                estimated_steps=150,
                completion_check="has_iron_pickaxe",
                updates_state={
                    "has_iron_pickaxe": True,
                    "has_axe": True,
                    "has_sword": True,
                    "has_shovel": True,
                    "resource_tier": ResourceTier.IRON,
                }
            )
        else:
            self._advance_phase(GamePhase.ADVANCED_BUILDING)
            return self.get_next_task()

    def _get_advanced_building_task(self) -> AutonomousTask:
        """Prepare for mega sanctuary"""
        # Gather resources for mega build
        if self.game_state.wood_logs < 200:
            return AutonomousTask(
                name="mass_wood_gathering",
                description="Gather massive amounts of wood",
                prompts=[
                    "chop down the tree and collect wood",
                    "pick up all wood logs",
                    "look for oak trees",
                    "chop down the tree, gather wood",
                    "collect all wood from ground",
                ],
                estimated_steps=600,
                completion_check="inventory_wood>=200",
                updates_state={"wood_logs": 200}
            )
        elif self.game_state.cobblestone < 500:
            return AutonomousTask(
                name="mass_stone_gathering",
                description="Gather massive amounts of stone",
                prompts=[
                    "mine stone blocks with pickaxe",
                    "collect cobblestone",
                    "break stone blocks, gather cobblestone",
                    "mine stone efficiently",
                ],
                estimated_steps=800,
                completion_check="inventory_cobblestone>=500",
                updates_state={"cobblestone": 500}
            )
        else:
            self._advance_phase(GamePhase.MEGA_SANCTUARY)
            return self.get_next_task()

    def _get_mega_sanctuary_task(self) -> AutonomousTask:
        """Build mega sanctuary - multi-phase construction"""
        progress = self.game_state.sanctuary_progress

        if progress < 0.1:
            return AutonomousTask(
                name="sanctuary_foundation",
                description="Build foundation for mega sanctuary",
                prompts=[
                    "build a 20x20 platform of cobblestone",
                    "place cobblestone blocks in a grid",
                    "create a massive platform",
                ],
                estimated_steps=500,
                completion_check="platform_built",
                updates_state={"sanctuary_progress": 0.1}
            )
        elif progress < 0.3:
            return AutonomousTask(
                name="sanctuary_outer_walls",
                description="Build outer walls",
                prompts=[
                    "build 10-block walls in a 20x20 square of stone",
                    "create tall walls using cobblestone",
                    "build perimeter walls",
                ],
                estimated_steps=800,
                completion_check="walls_built",
                updates_state={"sanctuary_progress": 0.3}
            )
        elif progress < 0.5:
            return AutonomousTask(
                name="sanctuary_towers",
                description="Build corner towers",
                prompts=[
                    "build a 15-block high tower of stone",
                    "create tower at corner",
                    "build pillar using cobblestone",
                ],
                estimated_steps=600,
                completion_check="towers_built",
                updates_state={"sanctuary_progress": 0.5}
            )
        elif progress < 0.7:
            return AutonomousTask(
                name="sanctuary_interior",
                description="Build interior rooms",
                prompts=[
                    "build interior walls to create rooms",
                    "create rooms inside sanctuary",
                    "build walls inside using planks",
                    "divide space into sections",
                ],
                estimated_steps=700,
                completion_check="interior_built",
                updates_state={"sanctuary_progress": 0.7}
            )
        elif progress < 0.9:
            return AutonomousTask(
                name="sanctuary_roof",
                description="Build roof structure",
                prompts=[
                    "build a 20x20 roof of planks",
                    "create roof over sanctuary",
                    "place roof blocks",
                ],
                estimated_steps=600,
                completion_check="roof_built",
                updates_state={"sanctuary_progress": 0.9}
            )
        elif progress < 1.0:
            return AutonomousTask(
                name="sanctuary_details",
                description="Add finishing touches",
                prompts=[
                    "place crafting tables inside",
                    "place furnaces in rooms",
                    "add lighting to sanctuary",
                    "create entrance to sanctuary",
                ],
                estimated_steps=400,
                completion_check="sanctuary_complete",
                updates_state={
                    "sanctuary_progress": 1.0,
                    "has_mega_sanctuary": True
                }
            )
        else:
            logger.info("MEGA SANCTUARY COMPLETE!")
            self._advance_phase(GamePhase.ENDGAME)
            return self.get_next_task()

    def _advance_phase(self, new_phase: GamePhase):
        """Advance to next gameplay phase"""
        logger.info(f"Advancing from {self.game_state.current_phase.value} to {new_phase.value}")
        self.game_state.current_phase = new_phase
        self.game_state.phase_steps = 0

    def update_state_from_observation(self, obs: Dict):
        """
        Update game state from environment observation

        Args:
            obs: MineRL/MineDojo observation
        """
        # Update health/hunger if available
        if 'life_stats' in obs:
            self.game_state.health = obs['life_stats'].get('health', 20.0)
            self.game_state.hunger = obs['life_stats'].get('food', 20.0)

        # Update inventory if available
        if 'inventory' in obs:
            inv = obs['inventory']
            self.game_state.wood_logs = inv.get('log', 0) + inv.get('log2', 0)
            self.game_state.planks = inv.get('planks', 0)
            self.game_state.cobblestone = inv.get('cobblestone', 0)
            self.game_state.coal = inv.get('coal', 0)
            self.game_state.iron_ore = inv.get('iron_ore', 0)
            self.game_state.iron_ingots = inv.get('iron_ingot', 0)
            self.game_state.diamonds = inv.get('diamond', 0)

        # Update step counter
        self.game_state.total_steps += 1
        self.game_state.phase_steps += 1

    def complete_current_task(self):
        """Mark current task as complete and update state"""
        if self.current_task:
            logger.info(f"Task completed: {self.current_task.name}")
            self.completed_tasks.append(self.current_task.name)

            # Apply state updates
            for key, value in self.current_task.updates_state.items():
                if hasattr(self.game_state, key):
                    setattr(self.game_state, key, value)

            self.current_task = None

    def get_status_summary(self) -> Dict:
        """Get current status summary"""
        return {
            "phase": self.game_state.current_phase.value,
            "resource_tier": self.game_state.resource_tier.value,
            "total_steps": self.game_state.total_steps,
            "phase_steps": self.game_state.phase_steps,
            "completed_tasks": len(self.completed_tasks),
            "has_basic_shelter": self.game_state.has_basic_shelter,
            "sanctuary_progress": f"{self.game_state.sanctuary_progress * 100:.0f}%",
            "resources": {
                "wood": self.game_state.wood_logs,
                "cobblestone": self.game_state.cobblestone,
                "iron_ingots": self.game_state.iron_ingots,
                "diamonds": self.game_state.diamonds,
            },
            "tools": {
                "wooden_pickaxe": self.game_state.has_wooden_pickaxe,
                "stone_pickaxe": self.game_state.has_stone_pickaxe,
                "iron_pickaxe": self.game_state.has_iron_pickaxe,
                "diamond_pickaxe": self.game_state.has_diamond_pickaxe,
            }
        }


def create_full_gameplay_sequence() -> List[str]:
    """
    Create complete gameplay prompt sequence for autonomous play

    Returns:
        List of prompts in execution order
    """
    orchestrator = AutonomousGameplayOrchestrator()
    all_prompts = []

    while True:
        task = orchestrator.get_next_task()
        if task is None:
            break

        all_prompts.extend(task.prompts)
        orchestrator.complete_current_task()

    return all_prompts
