"""
World Builder Examples

Demonstrates various capabilities of the STEVE-1 World Builder system.
"""

import logging
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from steve1.world_builder import WorldBuilder

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def example_simple_tasks():
    """Example 1: Simple single-step tasks"""
    logger.info("\n" + "="*60)
    logger.info("Example 1: Simple Tasks")
    logger.info("="*60 + "\n")

    builder = WorldBuilder()

    simple_tasks = [
        "walk forward for 5 blocks",
        "place 3 dirt blocks in a row",
        "look at the sky",
        "gather wood from a tree",
    ]

    results = builder.build_batch(simple_tasks, max_steps_per_goal=100)

    for task, result in zip(simple_tasks, results):
        status = "✓" if result.success else "✗"
        logger.info(f"{status} {task}: {result.total_steps} steps in {result.execution_time:.1f}s")

    builder.close()


def example_medium_structures():
    """Example 2: Medium-complexity structures"""
    logger.info("\n" + "="*60)
    logger.info("Example 2: Medium Structures")
    logger.info("="*60 + "\n")

    builder = WorldBuilder()

    medium_tasks = [
        "build a 5x5 platform of dirt",
        "build a 5-block high wall of stone",
        "build a 10-block high pillar",
        "create a 3x3 platform and place torch in center",
    ]

    results = builder.build_batch(medium_tasks, max_steps_per_goal=300)

    for task, result in zip(medium_tasks, results):
        status = "✓" if result.success else "✗"
        logger.info(
            f"{status} {task}:\n"
            f"    Steps: {result.total_steps}\n"
            f"    Time: {result.execution_time:.1f}s\n"
            f"    Blocks: {result.blocks_placed}"
        )

    builder.close()


def example_complex_building():
    """Example 3: Complex multi-step building"""
    logger.info("\n" + "="*60)
    logger.info("Example 3: Complex Building")
    logger.info("="*60 + "\n")

    builder = WorldBuilder(
        enable_strategic=True,
        strategic_interval=50  # Replan every 50 steps
    )

    # Complex task requiring strategic planning
    goal = "build a simple house with walls, door, and roof"

    result = builder.build(
        goal,
        max_steps=1000,
        save_video=True,
        video_path="data/world_builder_videos/simple_house.mp4"
    )

    if result.success:
        logger.info(f"✓ Complex build successful!")
        logger.info(f"  Goal: {goal}")
        logger.info(f"  Total steps: {result.total_steps}")
        logger.info(f"  Execution time: {result.execution_time:.1f}s")
        logger.info(f"  Blocks placed: {result.blocks_placed}")
        logger.info(f"  Video saved: data/world_builder_videos/simple_house.mp4")
    else:
        logger.error(f"✗ Complex build failed: {result.error_message}")

    # Print metrics
    metrics = builder.get_metrics()
    logger.info("\nController Metrics:")
    logger.info(f"  Total steps: {metrics['controller_metrics']['controller']['total_steps']}")
    logger.info(f"  Strategic plans: {metrics['controller_metrics']['progress_tracker']}")

    builder.close()


def example_sequential_building():
    """Example 4: Sequential building tasks"""
    logger.info("\n" + "="*60)
    logger.info("Example 4: Sequential Building")
    logger.info("="*60 + "\n")

    builder = WorldBuilder()

    # Build multiple structures in sequence
    sequence = [
        "build a 4x4 platform of wood planks",
        "build 4 walls around the platform, 5 blocks high",
        "build a flat roof of wood planks",
        "create a door opening in one wall",
    ]

    logger.info("Building structure step by step...")

    for i, step in enumerate(sequence, 1):
        logger.info(f"\nStep {i}/{len(sequence)}: {step}")
        result = builder.build(step, max_steps=200, save_video=False)

        if result.success:
            logger.info(f"  ✓ Completed in {result.total_steps} steps")
        else:
            logger.error(f"  ✗ Failed: {result.error_message}")
            break

    builder.close()


def example_with_metrics():
    """Example 5: Monitor execution metrics"""
    logger.info("\n" + "="*60)
    logger.info("Example 5: Metrics Monitoring")
    logger.info("="*60 + "\n")

    builder = WorldBuilder()

    goal = "build a 7x7 platform of cobblestone"

    logger.info(f"Building: {goal}")
    logger.info("Monitoring execution metrics...\n")

    result = builder.build(goal, max_steps=500)

    # Get detailed metrics
    metrics = builder.get_metrics()

    logger.info("\n" + "-"*60)
    logger.info("Execution Metrics:")
    logger.info("-"*60)

    # Controller metrics
    controller_metrics = metrics['controller_metrics']
    logger.info(f"\nController:")
    logger.info(f"  Total steps: {controller_metrics['controller']['total_steps']}")
    logger.info(f"  Current goal: {controller_metrics['controller']['current_goal']}")

    # State monitor metrics
    logger.info(f"\nState Monitor:")
    logger.info(f"  Observations tracked: {controller_metrics['state_monitor']['observations_tracked']}")
    logger.info(f"  Current health: {controller_metrics['state_monitor']['current_health']}")
    logger.info(f"  Current position: {controller_metrics['state_monitor']['current_position']}")

    # Progress tracker metrics
    logger.info(f"\nProgress Tracker:")
    progress_metrics = controller_metrics['progress_tracker']
    logger.info(f"  Total steps: {progress_metrics['total_steps']}")
    if progress_metrics['has_active_plan']:
        logger.info(f"  Total tasks: {progress_metrics['total_tasks']}")
        logger.info(f"  Completed tasks: {progress_metrics['completed_tasks']}")
        logger.info(f"  Overall progress: {progress_metrics['overall_progress']:.1f}%")

    # Router metrics
    logger.info(f"\nModel Router:")
    router_metrics = controller_metrics['router']
    logger.info(f"  Total requests: {router_metrics['total_requests']}")
    logger.info(f"  Cache hits: {router_metrics['cache_hits']}")
    if router_metrics['total_requests'] > 0:
        cache_hit_rate = router_metrics.get('cache_hit_rate', 0) * 100
        logger.info(f"  Cache hit rate: {cache_hit_rate:.1f}%")

    builder.close()


def example_error_recovery():
    """Example 6: Demonstrate error recovery"""
    logger.info("\n" + "="*60)
    logger.info("Example 6: Error Recovery")
    logger.info("="*60 + "\n")

    builder = WorldBuilder(
        enable_reactive=True  # Enable reactive layer for error recovery
    )

    # Task that might encounter obstacles
    goal = "build a 10-block long path of stone"

    logger.info(f"Building: {goal}")
    logger.info("Reactive layer enabled for error recovery")

    result = builder.build(goal, max_steps=300)

    if result.success:
        logger.info(f"✓ Completed with error recovery")
        logger.info(f"  Total steps: {result.total_steps}")
    else:
        logger.error(f"✗ Failed: {result.error_message}")

    builder.close()


def run_all_examples():
    """Run all examples"""
    logger.info("\n" + "="*60)
    logger.info("STEVE-1 World Builder Examples")
    logger.info("="*60)

    examples = [
        ("Simple Tasks", example_simple_tasks),
        ("Medium Structures", example_medium_structures),
        ("Complex Building", example_complex_building),
        ("Sequential Building", example_sequential_building),
        ("Metrics Monitoring", example_with_metrics),
        ("Error Recovery", example_error_recovery),
    ]

    for name, example_func in examples:
        try:
            logger.info(f"\n{'#'*60}")
            logger.info(f"Running: {name}")
            logger.info(f"{'#'*60}\n")
            example_func()
        except Exception as e:
            logger.error(f"Example '{name}' failed: {e}")
            import traceback
            traceback.print_exc()

        logger.info(f"\n{'#'*60}")
        logger.info(f"Completed: {name}")
        logger.info(f"{'#'*60}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="STEVE-1 World Builder Examples")
    parser.add_argument(
        '--example',
        type=str,
        choices=['simple', 'medium', 'complex', 'sequential', 'metrics', 'recovery', 'all'],
        default='all',
        help='Which example to run'
    )

    args = parser.parse_args()

    example_map = {
        'simple': example_simple_tasks,
        'medium': example_medium_structures,
        'complex': example_complex_building,
        'sequential': example_sequential_building,
        'metrics': example_with_metrics,
        'recovery': example_error_recovery,
        'all': run_all_examples,
    }

    example_func = example_map[args.example]
    example_func()

    logger.info("\n" + "="*60)
    logger.info("Examples completed!")
    logger.info("="*60)
