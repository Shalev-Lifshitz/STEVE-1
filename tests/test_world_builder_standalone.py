"""
Standalone Test Suite for STEVE-1 World Builder Components

Tests core components without requiring full STEVE-1 dependencies.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import unittest
from unittest.mock import Mock
import logging

# Test only the components that don't require external dependencies
from steve1.world_builder.prompt_generator import (
    PromptGenerator,
    ActionType,
    generate_prompt
)
from steve1.world_builder.state_monitor import GameContext
from steve1.world_builder.progress_tracker import (
    Task,
    ExecutionPlan,
    TaskStatus,
    CompletionCriteria
)

logging.basicConfig(level=logging.WARNING)


class TestPromptGenerator(unittest.TestCase):
    """Test prompt generation"""

    def setUp(self):
        self.generator = PromptGenerator()

    def test_movement_prompt(self):
        """Test movement prompt generation"""
        prompt = self.generator.generate(
            ActionType.MOVEMENT,
            direction="forward",
            distance="5"
        )
        self.assertIn("forward", prompt.lower())
        print(f"✓ Movement prompt: {prompt}")

    def test_building_prompt(self):
        """Test building prompt generation"""
        prompt = self.generator.generate(
            ActionType.BUILDING,
            block_type="dirt",
            structure="wall"
        )
        self.assertIn("dirt", prompt.lower())
        print(f"✓ Building prompt: {prompt}")

    def test_gathering_prompt(self):
        """Test gathering prompt generation"""
        prompt = self.generator.generate(
            ActionType.GATHERING,
            material="wood",
            count="10"
        )
        self.assertIn("wood", prompt.lower())
        print(f"✓ Gathering prompt: {prompt}")

    def test_from_description(self):
        """Test prompt generation from description"""
        descriptions = [
            "build a 5x5 platform of wood",
            "gather 10 stone blocks",
            "walk forward for 5 blocks",
            "look at the sky"
        ]

        for desc in descriptions:
            prompt = self.generator.generate_from_description(desc)
            self.assertIsInstance(prompt, str)
            self.assertGreater(len(prompt), 0)
            print(f"✓ '{desc}' → '{prompt}'")

    def test_building_sequence(self):
        """Test building sequence generation"""
        prompts = self.generator.generate_building_sequence(
            structure="wall",
            material="stone",
            dimensions=(5, 5, 1)
        )
        self.assertIsInstance(prompts, list)
        self.assertGreater(len(prompts), 0)
        print(f"✓ Wall sequence: {len(prompts)} prompts")
        for p in prompts:
            print(f"  - {p}")

    def test_prompt_validation(self):
        """Test prompt validation"""
        valid_prompt = "walk forward"
        invalid_prompt = "x" * 200  # too long

        self.assertTrue(self.generator.validate_prompt(valid_prompt))
        self.assertFalse(self.generator.validate_prompt(invalid_prompt))
        print(f"✓ Validation: '{valid_prompt}' valid, long prompt invalid")

    def test_all_action_types(self):
        """Test all action types can generate prompts"""
        test_cases = [
            (ActionType.MOVEMENT, {"direction": "forward"}),
            (ActionType.BUILDING, {"block_type": "stone"}),
            (ActionType.GATHERING, {"material": "wood"}),
            (ActionType.INTERACTION, {"target": "block"}),
            (ActionType.OBSERVATION, {}),
        ]

        for action_type, params in test_cases:
            prompt = self.generator.generate(action_type, **params)
            self.assertIsInstance(prompt, str)
            print(f"✓ {action_type.value}: {prompt}")


class TestGameContext(unittest.TestCase):
    """Test game context data structure"""

    def test_context_creation(self):
        """Test creating game context"""
        context = GameContext(
            inventory={"wood": 10, "stone": 5},
            health=15.0,
            position=(10.0, 64.0, 20.0)
        )

        self.assertEqual(context.inventory["wood"], 10)
        self.assertEqual(context.health, 15.0)
        self.assertEqual(context.position, (10.0, 64.0, 20.0))
        print(f"✓ Context created: {context.summary()}")

    def test_context_to_dict(self):
        """Test context serialization"""
        context = GameContext(health=20.0, hunger=15.0)
        context_dict = context.to_dict()

        self.assertIsInstance(context_dict, dict)
        self.assertEqual(context_dict["health"], 20.0)
        self.assertEqual(context_dict["hunger"], 15.0)
        print(f"✓ Context serialized: {len(context_dict)} fields")


class TestProgressTracker(unittest.TestCase):
    """Test progress tracking"""

    def test_task_creation(self):
        """Test task creation"""
        task = Task(
            id="test",
            description="Test task",
            completion_criteria=CompletionCriteria.TIME_BASED,
            expected_duration=50,
            timeout=100
        )

        self.assertEqual(task.id, "test")
        self.assertEqual(task.status, TaskStatus.PENDING)
        print(f"✓ Task created: {task.description}")

    def test_task_lifecycle(self):
        """Test task lifecycle"""
        task = Task(
            id="test",
            description="Build wall",
            completion_criteria=CompletionCriteria.TIME_BASED,
            expected_duration=50,
            timeout=100
        )

        # Start
        task.start(0)
        self.assertEqual(task.status, TaskStatus.IN_PROGRESS)
        print(f"✓ Task started")

        # Update progress
        task.update_progress(25, 50.0)
        self.assertEqual(task.completion_percentage, 50.0)
        print(f"✓ Task progress: {task.completion_percentage}%")

        # Complete
        task.complete(50)
        self.assertEqual(task.status, TaskStatus.COMPLETED)
        print(f"✓ Task completed in {task.elapsed_steps} steps")

    def test_task_timeout(self):
        """Test task timeout detection"""
        task = Task(
            id="test",
            description="Build wall",
            completion_criteria=CompletionCriteria.TIME_BASED,
            expected_duration=50,
            timeout=100
        )

        task.start(0)
        task.current_step = 150  # Past timeout

        self.assertTrue(task.is_timeout)
        print(f"✓ Timeout detected after {task.elapsed_steps} steps")

    def test_execution_plan(self):
        """Test execution plan"""
        tasks = [
            Task("task1", "Task 1", CompletionCriteria.TIME_BASED, 50, 100),
            Task("task2", "Task 2", CompletionCriteria.TIME_BASED, 50, 100),
            Task("task3", "Task 3", CompletionCriteria.TIME_BASED, 50, 100),
        ]

        plan = ExecutionPlan(goal="Build structure", tasks=tasks)

        self.assertEqual(plan.current_task_idx, 0)
        self.assertEqual(plan.current_task.id, "task1")
        self.assertFalse(plan.is_complete)
        print(f"✓ Plan created with {len(plan.tasks)} tasks")

        # Complete first task
        tasks[0].complete(50)
        plan.next_task()
        self.assertEqual(plan.current_task.id, "task2")
        print(f"✓ Moved to task 2")

        # Complete remaining tasks
        tasks[1].complete(100)
        tasks[2].complete(150)
        plan.next_task()
        plan.next_task()

        self.assertTrue(plan.is_complete)
        self.assertEqual(plan.completion_percentage, 100.0)
        print(f"✓ Plan complete: {plan.completion_percentage}%")


class TestIntegration(unittest.TestCase):
    """Integration tests for component interactions"""

    def test_prompt_to_task_flow(self):
        """Test flow from description to task to prompt"""
        generator = PromptGenerator()

        # Generate prompt from description
        description = "build a 5x5 platform of stone"
        prompt = generator.generate_from_description(description)

        # Create task
        task = Task(
            id="build_platform",
            description=description,
            completion_criteria=CompletionCriteria.TIME_BASED,
            expected_duration=200,
            timeout=500
        )

        task.start(0)

        self.assertIsInstance(prompt, str)
        self.assertEqual(task.status, TaskStatus.IN_PROGRESS)
        print(f"✓ Flow test: '{description}' → '{prompt}' → Task IN_PROGRESS")

    def test_multiple_building_prompts(self):
        """Test generating prompts for multi-step building"""
        generator = PromptGenerator()

        steps = [
            "find flat ground",
            "place first row of blocks",
            "place second row of blocks",
            "complete the platform"
        ]

        prompts = []
        for step in steps:
            prompt = generator.generate_from_description(step)
            prompts.append(prompt)

        self.assertEqual(len(prompts), len(steps))
        print(f"✓ Multi-step building: {len(prompts)} prompts generated")
        for i, (step, prompt) in enumerate(zip(steps, prompts), 1):
            print(f"  {i}. {step} → {prompt}")


def run_standalone_tests():
    """Run standalone test suite"""
    print("\n" + "="*70)
    print("STEVE-1 World Builder - Standalone Test Suite")
    print("="*70 + "\n")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestPromptGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestGameContext))
    suite.addTests(loader.loadTestsFromTestCase(TestProgressTracker))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "="*70)
    if result.wasSuccessful():
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")
    print("="*70 + "\n")

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_standalone_tests()
    exit(0 if success else 1)
