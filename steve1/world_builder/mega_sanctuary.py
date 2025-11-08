"""
Mega Sanctuary Builder for STEVE-1

Comprehensive system for building a massive, multi-room sanctuary
with detailed architectural planning and construction sequences.
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class SanctuaryComponent(Enum):
    """Components of the mega sanctuary"""
    FOUNDATION = "foundation"
    OUTER_WALLS = "outer_walls"
    CORNER_TOWERS = "corner_towers"
    MAIN_ENTRANCE = "main_entrance"
    CENTRAL_HALL = "central_hall"
    CRAFTING_WING = "crafting_wing"
    STORAGE_WING = "storage_wing"
    LIVING_QUARTERS = "living_quarters"
    ARMORY = "armory"
    FARM_AREA = "farm_area"
    ROOF_STRUCTURE = "roof_structure"
    BATTLEMENTS = "battlements"
    LIGHTING_SYSTEM = "lighting_system"
    DECORATIONS = "decorations"


@dataclass
class BuildingPhase:
    """A phase in the sanctuary construction"""
    name: str
    component: SanctuaryComponent
    prompts: List[str]
    estimated_blocks: int
    estimated_steps: int
    description: str


class MegaSanctuaryArchitect:
    """
    Architect for mega sanctuary construction

    Designs and generates construction sequences for a massive
    multi-room sanctuary with towers, wings, and detailed interior.
    """

    def __init__(
        self,
        width: int = 30,
        length: int = 30,
        wall_height: int = 12,
        tower_height: int = 20
    ):
        """
        Initialize sanctuary architect

        Args:
            width: Sanctuary width in blocks
            length: Sanctuary length in blocks
            wall_height: Height of main walls
            tower_height: Height of corner towers
        """
        self.width = width
        self.length = length
        self.wall_height = wall_height
        self.tower_height = tower_height

        # Material selections
        self.foundation_material = "stone"
        self.wall_material = "cobblestone"
        self.floor_material = "planks"
        self.roof_material = "wood"
        self.tower_material = "stone_bricks"

        logger.info(f"Mega Sanctuary Architect initialized: {width}x{length}, walls={wall_height}h")

    def generate_full_build_sequence(self) -> List[BuildingPhase]:
        """
        Generate complete build sequence for mega sanctuary

        Returns:
            List of building phases in construction order
        """
        phases = []

        # Phase 1: Foundation
        phases.append(self._generate_foundation_phase())

        # Phase 2: Outer Walls
        phases.append(self._generate_outer_walls_phase())

        # Phase 3: Corner Towers
        phases.extend(self._generate_tower_phases())

        # Phase 4: Main Entrance
        phases.append(self._generate_entrance_phase())

        # Phase 5: Floor Division
        phases.append(self._generate_floor_division_phase())

        # Phase 6: Central Hall
        phases.append(self._generate_central_hall_phase())

        # Phase 7: Crafting Wing
        phases.append(self._generate_crafting_wing_phase())

        # Phase 8: Storage Wing
        phases.append(self._generate_storage_wing_phase())

        # Phase 9: Living Quarters
        phases.append(self._generate_living_quarters_phase())

        # Phase 10: Armory
        phases.append(self._generate_armory_phase())

        # Phase 11: Roof Structure
        phases.append(self._generate_roof_phase())

        # Phase 12: Battlements
        phases.append(self._generate_battlements_phase())

        # Phase 13: Lighting
        phases.append(self._generate_lighting_phase())

        # Phase 14: Decorations
        phases.append(self._generate_decorations_phase())

        logger.info(f"Generated {len(phases)} building phases")
        return phases

    def _generate_foundation_phase(self) -> BuildingPhase:
        """Generate foundation building phase"""
        prompts = [
            f"clear ground area for {self.width}x{self.length} foundation",
            "dig down to flatten ground",
            f"build a {self.width}x{self.length} platform of {self.foundation_material}",
            f"place {self.foundation_material} blocks in a grid pattern",
            f"create solid {self.width} by {self.length} foundation",
            "fill foundation completely with stone blocks",
        ]

        return BuildingPhase(
            name="Foundation",
            component=SanctuaryComponent.FOUNDATION,
            prompts=prompts,
            estimated_blocks=self.width * self.length,
            estimated_steps=600,
            description=f"Solid {self.width}x{self.length} foundation platform"
        )

    def _generate_outer_walls_phase(self) -> BuildingPhase:
        """Generate outer walls building phase"""
        prompts = [
            f"build {self.wall_height}-block walls in a {self.width}x{self.length} square of {self.wall_material}",
            f"create {self.wall_height} block high wall using {self.wall_material}",
            f"build north wall {self.width} blocks long, {self.wall_height} blocks high",
            f"build south wall {self.width} blocks long, {self.wall_height} blocks high",
            f"build east wall {self.length} blocks long, {self.wall_height} blocks high",
            f"build west wall {self.length} blocks long, {self.wall_height} blocks high",
            "connect all walls at corners",
        ]

        total_perimeter = 2 * (self.width + self.length)
        estimated_blocks = total_perimeter * self.wall_height

        return BuildingPhase(
            name="Outer Walls",
            component=SanctuaryComponent.OUTER_WALLS,
            prompts=prompts,
            estimated_blocks=estimated_blocks,
            estimated_steps=1000,
            description=f"Perimeter walls {self.wall_height} blocks high"
        )

    def _generate_tower_phases(self) -> List[BuildingPhase]:
        """Generate corner tower building phases"""
        towers = []

        # Four corner towers
        corners = ["northwest", "northeast", "southwest", "southeast"]

        for corner in corners:
            prompts = [
                f"build {self.tower_height}-block high tower at {corner} corner",
                f"create 5x5 tower base at {corner} corner using {self.tower_material}",
                f"build tower upward to {self.tower_height} blocks using {self.tower_material}",
                f"add floor platforms every 5 blocks in {corner} tower",
            ]

            towers.append(BuildingPhase(
                name=f"{corner.title()} Tower",
                component=SanctuaryComponent.CORNER_TOWERS,
                prompts=prompts,
                estimated_blocks=5 * 5 * self.tower_height,
                estimated_steps=400,
                description=f"Corner tower at {corner}"
            ))

        return towers

    def _generate_entrance_phase(self) -> BuildingPhase:
        """Generate main entrance phase"""
        prompts = [
            "create 4-block wide entrance in south wall",
            "build entrance archway using stone bricks",
            "clear entrance opening",
            "build entrance pillars on both sides",
            "add decorative blocks around entrance",
        ]

        return BuildingPhase(
            name="Main Entrance",
            component=SanctuaryComponent.MAIN_ENTRANCE,
            prompts=prompts,
            estimated_blocks=50,
            estimated_steps=200,
            description="Grand entrance with archway"
        )

    def _generate_floor_division_phase(self) -> BuildingPhase:
        """Generate interior floor phase"""
        prompts = [
            f"build interior floor of {self.floor_material}",
            f"place {self.floor_material} blocks to cover entire interior",
            "create smooth floor surface",
            f"fill interior with {self.floor_material} floor",
        ]

        interior_area = (self.width - 2) * (self.length - 2)

        return BuildingPhase(
            name="Interior Flooring",
            component=SanctuaryComponent.CENTRAL_HALL,
            prompts=prompts,
            estimated_blocks=interior_area,
            estimated_steps=500,
            description="Interior floor covering"
        )

    def _generate_central_hall_phase(self) -> BuildingPhase:
        """Generate central hall phase"""
        prompts = [
            "build interior walls to create central hall",
            "create 10-block wide central hallway",
            "build hallway running length of sanctuary",
            "add pillars along central hall",
            "build decorative columns in hall",
        ]

        return BuildingPhase(
            name="Central Hall",
            component=SanctuaryComponent.CENTRAL_HALL,
            prompts=prompts,
            estimated_blocks=200,
            estimated_steps=400,
            description="Main central hallway with pillars"
        )

    def _generate_crafting_wing_phase(self) -> BuildingPhase:
        """Generate crafting wing phase"""
        prompts = [
            "build crafting wing walls on east side",
            "create 8x8 crafting room",
            "build interior walls for crafting area",
            "place crafting tables in crafting room",
            "add furnaces in crafting wing",
            "create storage for crafting materials",
        ]

        return BuildingPhase(
            name="Crafting Wing",
            component=SanctuaryComponent.CRAFTING_WING,
            prompts=prompts,
            estimated_blocks=150,
            estimated_steps=350,
            description="Dedicated crafting and smelting area"
        )

    def _generate_storage_wing_phase(self) -> BuildingPhase:
        """Generate storage wing phase"""
        prompts = [
            "build storage wing walls on west side",
            "create 8x10 storage room",
            "build shelving walls in storage area",
            "create multiple storage sections",
            "add divisions for organized storage",
        ]

        return BuildingPhase(
            name="Storage Wing",
            component=SanctuaryComponent.STORAGE_WING,
            prompts=prompts,
            estimated_blocks=150,
            estimated_steps=350,
            description="Large organized storage area"
        )

    def _generate_living_quarters_phase(self) -> BuildingPhase:
        """Generate living quarters phase"""
        prompts = [
            "build living quarters in north section",
            "create bedroom area with walls",
            "build 6x8 bedroom chamber",
            "add interior walls for private rooms",
            "create comfortable living space",
        ]

        return BuildingPhase(
            name="Living Quarters",
            component=SanctuaryComponent.LIVING_QUARTERS,
            prompts=prompts,
            estimated_blocks=120,
            estimated_steps=300,
            description="Private living and sleeping area"
        )

    def _generate_armory_phase(self) -> BuildingPhase:
        """Generate armory phase"""
        prompts = [
            "build armory room near entrance",
            "create 6x6 armory chamber",
            "build weapon storage walls",
            "add armor display areas",
        ]

        return BuildingPhase(
            name="Armory",
            component=SanctuaryComponent.ARMORY,
            prompts=prompts,
            estimated_blocks=80,
            estimated_steps=250,
            description="Weapon and armor storage"
        )

    def _generate_roof_phase(self) -> BuildingPhase:
        """Generate roof structure phase"""
        prompts = [
            f"build {self.width}x{self.length} roof of {self.roof_material}",
            f"place {self.roof_material} blocks to cover entire sanctuary",
            "create complete roof coverage",
            "build roof at top of walls",
            "seal sanctuary with roof",
        ]

        roof_area = self.width * self.length

        return BuildingPhase(
            name="Roof Structure",
            component=SanctuaryComponent.ROOF_STRUCTURE,
            prompts=prompts,
            estimated_blocks=roof_area,
            estimated_steps=700,
            description="Complete roof covering"
        )

    def _generate_battlements_phase(self) -> BuildingPhase:
        """Generate battlements phase"""
        prompts = [
            "build battlements on top of walls",
            "create defensive wall tops",
            "add crenellations to wall tops",
            "build parapet around roof edge",
        ]

        return BuildingPhase(
            name="Battlements",
            component=SanctuaryComponent.BATTLEMENTS,
            prompts=prompts,
            estimated_blocks=100,
            estimated_steps=300,
            description="Defensive battlements and parapets"
        )

    def _generate_lighting_phase(self) -> BuildingPhase:
        """Generate lighting system phase"""
        prompts = [
            "place torches along all walls",
            "add lighting in central hall",
            "place torches in all rooms",
            "light up crafting wing",
            "add torches to storage wing",
            "illuminate living quarters",
            "place torches on battlements",
        ]

        return BuildingPhase(
            name="Lighting System",
            component=SanctuaryComponent.LIGHTING_SYSTEM,
            prompts=prompts,
            estimated_blocks=80,
            estimated_steps=350,
            description="Complete interior and exterior lighting"
        )

    def _generate_decorations_phase(self) -> BuildingPhase:
        """Generate decorations phase"""
        prompts = [
            "add decorative blocks to entrance",
            "place decorations in central hall",
            "add finishing touches to rooms",
            "create decorative patterns on walls",
            "add aesthetic details throughout",
        ]

        return BuildingPhase(
            name="Decorations",
            component=SanctuaryComponent.DECORATIONS,
            prompts=prompts,
            estimated_blocks=50,
            estimated_steps=250,
            description="Aesthetic finishing touches"
        )

    def get_total_estimates(self) -> Dict:
        """Get total resource and time estimates"""
        phases = self.generate_full_build_sequence()

        total_blocks = sum(p.estimated_blocks for p in phases)
        total_steps = sum(p.estimated_steps for p in phases)

        return {
            "total_phases": len(phases),
            "total_blocks": total_blocks,
            "total_steps": total_steps,
            "estimated_time_minutes": total_steps / 20 / 60,  # 20 ticks/sec
            "dimensions": f"{self.width}x{self.length}x{self.wall_height}",
        }

    def get_material_requirements(self) -> Dict[str, int]:
        """Estimate material requirements"""
        phases = self.generate_full_build_sequence()

        # Rough material estimates
        total_blocks = sum(p.estimated_blocks for p in phases)

        return {
            "cobblestone": int(total_blocks * 0.5),  # 50% cobblestone
            "stone": int(total_blocks * 0.2),  # 20% stone
            "planks": int(total_blocks * 0.2),  # 20% planks
            "wood": int(total_blocks * 0.05),  # 5% wood
            "stone_bricks": int(total_blocks * 0.05),  # 5% stone bricks
            "torches": 80,  # For lighting
            "total_blocks": total_blocks,
        }

    def get_all_prompts(self) -> List[str]:
        """Get all prompts in sequence"""
        phases = self.generate_full_build_sequence()
        all_prompts = []

        for phase in phases:
            logger.info(f"Phase: {phase.name} ({len(phase.prompts)} prompts)")
            all_prompts.extend(phase.prompts)

        return all_prompts


def create_mega_sanctuary_prompts(
    size: str = "large"
) -> Tuple[List[str], Dict]:
    """
    Create mega sanctuary prompts with specified size

    Args:
        size: "small" (20x20), "medium" (30x30), "large" (40x40), "massive" (50x50)

    Returns:
        Tuple of (prompt_list, metadata)
    """
    size_configs = {
        "small": {"width": 20, "length": 20, "wall_height": 10, "tower_height": 15},
        "medium": {"width": 30, "length": 30, "wall_height": 12, "tower_height": 20},
        "large": {"width": 40, "length": 40, "wall_height": 15, "tower_height": 25},
        "massive": {"width": 50, "length": 50, "wall_height": 18, "tower_height": 30},
    }

    config = size_configs.get(size, size_configs["medium"])

    architect = MegaSanctuaryArchitect(**config)

    prompts = architect.get_all_prompts()
    estimates = architect.get_total_estimates()
    materials = architect.get_material_requirements()

    metadata = {
        "size": size,
        "config": config,
        "estimates": estimates,
        "materials": materials,
        "total_prompts": len(prompts),
    }

    return prompts, metadata


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Test sanctuary generation
    logger.info("Generating MEGA SANCTUARY build sequence...")

    architect = MegaSanctuaryArchitect(width=30, length=30, wall_height=12, tower_height=20)

    # Get build sequence
    phases = architect.generate_full_build_sequence()

    logger.info(f"\n{'='*60}")
    logger.info("MEGA SANCTUARY BUILD PLAN")
    logger.info(f"{'='*60}\n")

    for i, phase in enumerate(phases, 1):
        logger.info(f"{i}. {phase.name}")
        logger.info(f"   Component: {phase.component.value}")
        logger.info(f"   Description: {phase.description}")
        logger.info(f"   Blocks: {phase.estimated_blocks}")
        logger.info(f"   Steps: {phase.estimated_steps}")
        logger.info(f"   Prompts: {len(phase.prompts)}")
        logger.info("")

    # Get totals
    estimates = architect.get_total_estimates()
    materials = architect.get_material_requirements()

    logger.info(f"{'='*60}")
    logger.info("TOTAL ESTIMATES")
    logger.info(f"{'='*60}")
    logger.info(f"Total Phases: {estimates['total_phases']}")
    logger.info(f"Total Blocks: {estimates['total_blocks']}")
    logger.info(f"Total Steps: {estimates['total_steps']}")
    logger.info(f"Estimated Time: {estimates['estimated_time_minutes']:.1f} minutes")
    logger.info(f"Dimensions: {estimates['dimensions']}")

    logger.info(f"\n{'='*60}")
    logger.info("MATERIAL REQUIREMENTS")
    logger.info(f"{'='*60}")
    for material, count in materials.items():
        logger.info(f"{material}: {count}")
