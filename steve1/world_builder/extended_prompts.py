"""
Extended Prompt Library for STEVE-1

Comprehensive collection of prompts for autonomous gameplay,
organized by category and complexity.
"""

import logging
from typing import Dict, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PromptCategory:
    """A category of related prompts"""
    name: str
    prompts: List[str]
    description: str


class ExtendedPromptLibrary:
    """
    Extended library of STEVE-1 prompts for autonomous gameplay

    Provides hundreds of tested prompts organized by category for
    complete Minecraft survival gameplay.
    """

    # Resource Gathering Prompts
    WOOD_GATHERING = PromptCategory(
        name="Wood Gathering",
        description="Prompts for gathering wood resources",
        prompts=[
            "chop down the tree and collect wood",
            "chop down the tree, gather wood, pick up wood",
            "break tree, collect wood logs",
            "punch tree and collect wood",
            "gather wood from oak trees",
            "look for trees and chop them down",
            "collect wood logs from ground",
            "chop tree and pick up all wood",
        ]
    )

    STONE_GATHERING = PromptCategory(
        name="Stone Gathering",
        description="Prompts for mining stone and cobblestone",
        prompts=[
            "mine stone blocks with pickaxe",
            "break stone blocks, collect cobblestone",
            "gather cobblestone from stone",
            "mine stone using pickaxe",
            "break stone and pick up cobblestone",
            "collect cobblestone",
            "mine underground stone",
            "gather stone blocks",
        ]
    )

    COAL_GATHERING = PromptCategory(
        name="Coal Gathering",
        description="Prompts for mining coal",
        prompts=[
            "mine coal ore with pickaxe",
            "look for coal ore in stone",
            "break coal ore and collect coal",
            "gather coal from ore",
            "mine coal ore blocks",
            "collect coal from stone",
            "find and mine coal ore",
        ]
    )

    IRON_GATHERING = PromptCategory(
        name="Iron Gathering",
        description="Prompts for mining iron ore",
        prompts=[
            "mine iron ore with stone pickaxe",
            "look for iron ore underground",
            "break iron ore and collect it",
            "gather iron ore from caves",
            "mine iron ore blocks",
            "collect iron ore",
            "find and mine iron ore",
        ]
    )

    DIAMOND_GATHERING = PromptCategory(
        name="Diamond Gathering",
        description="Prompts for mining diamonds",
        prompts=[
            "mine diamond ore with iron pickaxe",
            "look for diamond ore at low levels",
            "carefully mine diamond ore",
            "gather diamonds from ore",
            "mine diamond ore blocks",
            "collect diamonds",
        ]
    )

    FOOD_GATHERING = PromptCategory(
        name="Food Gathering",
        description="Prompts for gathering food",
        prompts=[
            "kill animals for food",
            "hunt pigs for porkchops",
            "hunt cows for beef",
            "hunt chickens for chicken",
            "collect food from animals",
            "break tall grass for seeds",
            "gather seeds from grass",
            "pick up food from ground",
        ]
    )

    # Crafting Prompts
    BASIC_CRAFTING = PromptCategory(
        name="Basic Crafting",
        description="Basic crafting operations",
        prompts=[
            "open inventory",
            "craft wooden planks from logs",
            "craft planks from wood",
            "craft sticks from planks",
            "craft crafting table from planks",
            "place crafting table on ground",
            "use crafting table",
            "open crafting table",
        ]
    )

    TOOL_CRAFTING = PromptCategory(
        name="Tool Crafting",
        description="Crafting tools",
        prompts=[
            "craft wooden pickaxe from planks and sticks",
            "craft stone pickaxe from cobblestone and sticks",
            "craft iron pickaxe from iron ingots and sticks",
            "craft diamond pickaxe from diamonds and sticks",
            "craft wooden axe from planks and sticks",
            "craft stone axe from cobblestone and sticks",
            "craft iron axe from iron ingots and sticks",
            "craft wooden sword from planks and sticks",
            "craft stone sword from cobblestone and sticks",
            "craft iron sword from iron ingots and sticks",
            "craft wooden shovel from planks and sticks",
            "craft stone shovel from cobblestone and sticks",
        ]
    )

    ADVANCED_CRAFTING = PromptCategory(
        name="Advanced Crafting",
        description="Advanced crafting operations",
        prompts=[
            "craft furnace from cobblestone",
            "place furnace next to crafting table",
            "use furnace to smelt ore",
            "place iron ore in furnace",
            "place coal in furnace as fuel",
            "collect iron ingots from furnace",
            "craft chest from planks",
            "place chest for storage",
            "craft bed from planks and wool",
        ]
    )

    # Movement Prompts
    EXPLORATION = PromptCategory(
        name="Exploration",
        description="Movement and exploration",
        prompts=[
            "walk forward",
            "move forward for 10 blocks",
            "go forward and look around",
            "walk forward while looking for trees",
            "explore the area",
            "walk around and survey surroundings",
            "move forward and scan for resources",
            "navigate forward",
            "go forward while looking at the ground",
        ]
    )

    NAVIGATION = PromptCategory(
        name="Navigation",
        description="Directional navigation",
        prompts=[
            "walk north",
            "move south for 20 blocks",
            "go east while looking for shelter",
            "walk west and gather resources",
            "navigate to higher ground",
            "move to open area",
            "walk to flat terrain",
            "go to nearby trees",
        ]
    )

    # Building Prompts
    SIMPLE_STRUCTURES = PromptCategory(
        name="Simple Structures",
        description="Basic building structures",
        prompts=[
            "place dirt block",
            "build a 3x3 platform of dirt",
            "build a 5x5 platform of cobblestone",
            "create a flat platform",
            "build a 5-block high pillar of dirt",
            "build a 3-block high wall of cobblestone",
            "place blocks in a line",
            "build a simple wall",
        ]
    )

    SHELTER_BUILDING = PromptCategory(
        name="Shelter Building",
        description="Building shelters",
        prompts=[
            "build walls for shelter",
            "create a 5x5 room of dirt",
            "build 5-block walls in a square",
            "build shelter walls using cobblestone",
            "create enclosed space",
            "build 7x7 shelter walls",
            "build walls 6 blocks high",
            "create protective shelter",
        ]
    )

    ROOF_BUILDING = PromptCategory(
        name="Roof Building",
        description="Building roofs",
        prompts=[
            "build roof over shelter",
            "create a 5x5 roof of dirt",
            "build a 7x7 roof of planks",
            "place roof blocks to cover shelter",
            "build roof of wood",
            "create flat roof over structure",
            "seal shelter with roof",
        ]
    )

    COMPLEX_STRUCTURES = PromptCategory(
        name="Complex Structures",
        description="Complex building projects",
        prompts=[
            "build a house with walls and roof",
            "create a tower 15 blocks high",
            "build multiple room structure",
            "construct large building",
            "build fortress walls",
            "create defensive structure",
            "build multi-level building",
        ]
    )

    # Observation Prompts
    OBSERVATION = PromptCategory(
        name="Observation",
        description="Looking and scanning",
        prompts=[
            "look around",
            "scan the area",
            "look at the sky",
            "look at the ground",
            "look up",
            "look down",
            "observe surroundings",
            "scan for resources",
            "look for trees",
            "look for animals",
            "scan for dangers",
        ]
    )

    # Combat and Safety Prompts
    COMBAT = PromptCategory(
        name="Combat",
        description="Fighting and defense",
        prompts=[
            "attack the zombie",
            "fight hostile mob",
            "defend against enemy",
            "attack with sword",
            "hit the mob",
            "fight the skeleton",
            "attack the spider",
        ]
    )

    SAFETY = PromptCategory(
        name="Safety",
        description="Safety and retreat",
        prompts=[
            "run away from danger",
            "sprint away from mob",
            "retreat to safety",
            "escape from enemy",
            "run to shelter",
            "flee from hostile mob",
            "move away from danger",
        ]
    )

    # Farming Prompts
    FARMING = PromptCategory(
        name="Farming",
        description="Farming operations",
        prompts=[
            "till soil with hoe",
            "plant seeds in tilled soil",
            "plant wheat seeds",
            "harvest wheat",
            "collect wheat from farm",
            "plant crops",
            "tend to farm",
        ]
    )

    # Mining Prompts
    MINING = PromptCategory(
        name="Mining",
        description="Mining operations",
        prompts=[
            "dig down into ground",
            "mine downward",
            "create mine shaft",
            "dig staircase down",
            "mine tunnel forward",
            "dig out cave",
            "mine in straight line",
            "create mining tunnel",
        ]
    )

    def __init__(self):
        """Initialize extended prompt library"""
        self.categories = {
            "wood_gathering": self.WOOD_GATHERING,
            "stone_gathering": self.STONE_GATHERING,
            "coal_gathering": self.COAL_GATHERING,
            "iron_gathering": self.IRON_GATHERING,
            "diamond_gathering": self.DIAMOND_GATHERING,
            "food_gathering": self.FOOD_GATHERING,
            "basic_crafting": self.BASIC_CRAFTING,
            "tool_crafting": self.TOOL_CRAFTING,
            "advanced_crafting": self.ADVANCED_CRAFTING,
            "exploration": self.EXPLORATION,
            "navigation": self.NAVIGATION,
            "simple_structures": self.SIMPLE_STRUCTURES,
            "shelter_building": self.SHELTER_BUILDING,
            "roof_building": self.ROOF_BUILDING,
            "complex_structures": self.COMPLEX_STRUCTURES,
            "observation": self.OBSERVATION,
            "combat": self.COMBAT,
            "safety": self.SAFETY,
            "farming": self.FARMING,
            "mining": self.MINING,
        }

        logger.info(f"Extended Prompt Library initialized with {len(self.categories)} categories")

    def get_category(self, category_name: str) -> List[str]:
        """Get prompts for a specific category"""
        category = self.categories.get(category_name)
        if category:
            return category.prompts
        return []

    def get_all_prompts(self) -> List[str]:
        """Get all prompts from all categories"""
        all_prompts = []
        for category in self.categories.values():
            all_prompts.extend(category.prompts)
        return all_prompts

    def get_prompts_by_phase(self, phase: str) -> List[str]:
        """
        Get prompts relevant to a gameplay phase

        Args:
            phase: "early", "mid", "late", "endgame"
        """
        phase_mapping = {
            "early": ["wood_gathering", "basic_crafting", "exploration", "observation"],
            "mid": ["stone_gathering", "tool_crafting", "shelter_building", "food_gathering"],
            "late": ["iron_gathering", "advanced_crafting", "complex_structures", "mining"],
            "endgame": ["diamond_gathering", "complex_structures"],
        }

        categories = phase_mapping.get(phase, [])
        prompts = []
        for cat in categories:
            prompts.extend(self.get_category(cat))

        return prompts

    def get_library_stats(self) -> Dict:
        """Get statistics about the prompt library"""
        stats = {
            "total_categories": len(self.categories),
            "total_prompts": len(self.get_all_prompts()),
            "categories": {}
        }

        for name, category in self.categories.items():
            stats["categories"][name] = {
                "name": category.name,
                "prompt_count": len(category.prompts),
                "description": category.description
            }

        return stats


# Convenience functions

def get_survival_progression_prompts() -> List[str]:
    """Get prompts for full survival progression"""
    library = ExtendedPromptLibrary()

    progression = []
    progression.extend(library.get_prompts_by_phase("early"))
    progression.extend(library.get_prompts_by_phase("mid"))
    progression.extend(library.get_prompts_by_phase("late"))
    progression.extend(library.get_prompts_by_phase("endgame"))

    return progression


def get_sanctuary_building_prompts() -> List[str]:
    """Get prompts for sanctuary building"""
    library = ExtendedPromptLibrary()

    prompts = []
    prompts.extend(library.get_category("simple_structures"))
    prompts.extend(library.get_category("shelter_building"))
    prompts.extend(library.get_category("roof_building"))
    prompts.extend(library.get_category("complex_structures"))

    return prompts


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Test prompt library
    library = ExtendedPromptLibrary()

    stats = library.get_library_stats()

    logger.info(f"\n{'='*60}")
    logger.info("EXTENDED PROMPT LIBRARY STATS")
    logger.info(f"{'='*60}\n")

    logger.info(f"Total Categories: {stats['total_categories']}")
    logger.info(f"Total Prompts: {stats['total_prompts']}\n")

    for cat_name, cat_stats in stats['categories'].items():
        logger.info(f"{cat_stats['name']}: {cat_stats['prompt_count']} prompts")
        logger.info(f"  {cat_stats['description']}")
