#!/usr/bin/env python3
"""
Autonomous Gameplay Demo

Quick examples demonstrating the autonomous gameplay system.
"""

import logging
from steve1.world_builder.autonomous_gameplay import AutonomousGameplayOrchestrator
from steve1.world_builder.mega_sanctuary import MegaSanctuaryArchitect, create_mega_sanctuary_prompts
from steve1.world_builder.extended_prompts import ExtendedPromptLibrary

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_orchestrator():
    """Demonstrate autonomous gameplay orchestrator"""
    logger.info("\n" + "="*60)
    logger.info("DEMO: Autonomous Gameplay Orchestrator")
    logger.info("="*60 + "\n")

    orchestrator = AutonomousGameplayOrchestrator()

    # Get first 10 tasks
    for i in range(10):
        task = orchestrator.get_next_task()
        if not task:
            break

        logger.info(f"\nTask {i+1}: {task.name}")
        logger.info(f"  Phase: {orchestrator.game_state.current_phase.value}")
        logger.info(f"  Description: {task.description}")
        logger.info(f"  Prompts: {len(task.prompts)}")
        logger.info(f"  Estimated Steps: {task.estimated_steps}")

        # Show first prompt as example
        if task.prompts:
            logger.info(f"  Example Prompt: \"{task.prompts[0]}\"")

        # Simulate task completion
        orchestrator.complete_current_task()

    # Show final status
    status = orchestrator.get_status_summary()
    logger.info(f"\nFinal Status:")
    logger.info(f"  Phase: {status['phase']}")
    logger.info(f"  Completed Tasks: {status['completed_tasks']}")


def demo_mega_sanctuary():
    """Demonstrate mega sanctuary architect"""
    logger.info("\n" + "="*60)
    logger.info("DEMO: Mega Sanctuary Architect")
    logger.info("="*60 + "\n")

    # Create architect for medium sanctuary
    architect = MegaSanctuaryArchitect(
        width=30,
        length=30,
        wall_height=12,
        tower_height=20
    )

    # Get build phases
    phases = architect.generate_full_build_sequence()

    logger.info(f"Sanctuary Build Plan ({len(phases)} phases):\n")

    for i, phase in enumerate(phases, 1):
        logger.info(f"{i}. {phase.name}")
        logger.info(f"   Component: {phase.component.value}")
        logger.info(f"   Blocks: {phase.estimated_blocks}")
        logger.info(f"   Steps: {phase.estimated_steps}")
        logger.info(f"   Prompts: {len(phase.prompts)}")

    # Get totals
    estimates = architect.get_total_estimates()
    materials = architect.get_material_requirements()

    logger.info(f"\nTotal Estimates:")
    logger.info(f"  Total Blocks: {estimates['total_blocks']:,}")
    logger.info(f"  Total Steps: {estimates['total_steps']:,}")
    logger.info(f"  Estimated Time: {estimates['estimated_time_minutes']:.1f} minutes")

    logger.info(f"\nMaterial Requirements:")
    for material, count in materials.items():
        logger.info(f"  {material}: {count:,}")


def demo_prompt_library():
    """Demonstrate extended prompt library"""
    logger.info("\n" + "="*60)
    logger.info("DEMO: Extended Prompt Library")
    logger.info("="*60 + "\n")

    library = ExtendedPromptLibrary()

    # Get statistics
    stats = library.get_library_stats()

    logger.info(f"Library Statistics:")
    logger.info(f"  Total Categories: {stats['total_categories']}")
    logger.info(f"  Total Prompts: {stats['total_prompts']}\n")

    logger.info("Categories:")
    for cat_name, cat_stats in stats['categories'].items():
        logger.info(f"  {cat_stats['name']}: {cat_stats['prompt_count']} prompts")

    # Show examples from different categories
    logger.info(f"\nExample Prompts:")

    logger.info(f"\nWood Gathering:")
    for prompt in library.get_category("wood_gathering")[:3]:
        logger.info(f"  - {prompt}")

    logger.info(f"\nTool Crafting:")
    for prompt in library.get_category("tool_crafting")[:3]:
        logger.info(f"  - {prompt}")

    logger.info(f"\nShelter Building:")
    for prompt in library.get_category("shelter_building")[:3]:
        logger.info(f"  - {prompt}")

    # Get prompts by phase
    logger.info(f"\nPrompts by Game Phase:")
    for phase in ["early", "mid", "late"]:
        prompts = library.get_prompts_by_phase(phase)
        logger.info(f"  {phase.title()} game: {len(prompts)} prompts")


def demo_sanctuary_sizes():
    """Demonstrate different sanctuary sizes"""
    logger.info("\n" + "="*60)
    logger.info("DEMO: Sanctuary Size Comparison")
    logger.info("="*60 + "\n")

    sizes = ["small", "medium", "large", "massive"]

    for size in sizes:
        prompts, metadata = create_mega_sanctuary_prompts(size=size)

        logger.info(f"\n{size.upper()} Sanctuary:")
        logger.info(f"  Dimensions: {metadata['config']['width']}x{metadata['config']['length']}")
        logger.info(f"  Wall Height: {metadata['config']['wall_height']}")
        logger.info(f"  Tower Height: {metadata['config']['tower_height']}")
        logger.info(f"  Total Phases: {metadata['estimates']['total_phases']}")
        logger.info(f"  Total Blocks: {metadata['materials']['total_blocks']:,}")
        logger.info(f"  Total Prompts: {metadata['total_prompts']}")
        logger.info(f"  Estimated Time: {metadata['estimates']['estimated_time_minutes']:.1f} min")


def main():
    """Run all demos"""
    logger.info("\n" + "="*80)
    logger.info(" "*20 + "AUTONOMOUS GAMEPLAY DEMOS")
    logger.info("="*80)

    # Run demos
    demo_orchestrator()
    demo_mega_sanctuary()
    demo_prompt_library()
    demo_sanctuary_sizes()

    logger.info("\n" + "="*80)
    logger.info(" "*25 + "DEMOS COMPLETE")
    logger.info("="*80 + "\n")


if __name__ == "__main__":
    main()
