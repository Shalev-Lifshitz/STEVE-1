"""
Test Suite for STEVE-1 World Builder

Comprehensive tests for all world builder components.
"""

import unittest
import logging
from unittest.mock import Mock, MagicMock, patch
import numpy as np

from steve1.world_builder.prompt_generator import (
    PromptGenerator,
    ActionType,
    generate_prompt
)
from steve1.world_builder.state_monitor import (
    WorldStateMonitor,
    GameContext
)
from steve1.world_builder.progress_tracker import (
    ProgressTracker,
    Task,
    ExecutionPlan,
    TaskStatus,
    CompletionCriteria
)
from steve1.world_builder.hierarchical_controller import (
    StrategicPlanner,
    TacticalPlanner,
    ReactiveController,
    HierarchicalController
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

    def test_building_prompt(self):
        """Test building prompt generation"""
        prompt = self.generator.generate(
            ActionType.BUILDING,
            block_type="dirt",
            structure="wall"
        )
        self.assertIn("dirt", prompt.lower())

    def test_from_description(self):
        """Test prompt generation from description"""
        prompt = self.generator.generate_from_description(
            "build a 5x5 platform of wood"
        )
        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 0)

    def test_building_sequence(self):
        """Test building sequence generation"""
        prompts = self.generator.generate_building_sequence(
            structure="wall",
            material="stone",
            dimensions=(5, 5, 1)
        )
        self.assertIsInstance(prompts, list)
        self.assertGreater(len(prompts), 0)

    def test_prompt_validation(self):
        """Test prompt validation"""
        valid_prompt = "walk forward"
        invalid_prompt = "x" * 200  # too long

        self.assertTrue(self.generator.validate_prompt(valid_prompt))
        self.assertFalse(self.generator.validate_prompt(invalid_prompt))

    def test_convenience_function(self):
        """Test generate_prompt convenience function"""
        prompt = generate_prompt("gather wood")
        self.assertIsInstance(prompt, str)


class TestWorldStateMonitor(unittest.TestCase):
    """Test world state monitoring"""

    def setUp(self):
        self.monitor = WorldStateMonitor()

    def test_initial_state(self):
        """Test initial state"""
        self.assertIsNone(self.monitor.current_context)
        self.assertEqual(len(self.monitor.observation_history), 0)

    def test_update_context(self):
        """Test context update from observation"""
        obs = {
            'life_stats': {'life': 15.0, 'food': 18.0},
            'location_stats': {
                'pos': {'x': 10, 'y': 64, 'z': 20},
                'yaw': 45,
                'pitch': 0
            },
            'inventory': {},
            'entities': [],
            'time': 6000,
        }

        context = self.monitor.update(obs)

        self.assertIsInstance(context, GameContext)
        self.assertEqual(context.health, 15.0)
        self.assertEqual(context.hunger, 18.0)
        self.assertEqual(context.position, (10.0, 64.0, 20.0))

    def test_stuck_detection(self):
        """Test stuck detection"""
        # Create observations with no movement
        for i in range(25):
            obs = {
                'life_stats': {'life': 20.0, 'food': 20.0},
                'location_stats': {
                    'pos': {'x': 0, 'y': 64, 'z': 0},  # same position
                    'yaw': 0,
                    'pitch': 0
                },
                'inventory': {},
                'entities': [],
            }
            self.monitor.update(obs)

        self.assertTrue(self.monitor.is_stuck())

    def test_danger_detection(self):
        """Test danger detection"""
        # Low health
        context = GameContext(health=2.0)
        self.monitor.current_context = context
        self.assertTrue(self.monitor.is_dangerous())

        # Hostile mob
        context = GameContext(health=20.0, nearby_entities=["zombie"])
        self.monitor.current_context = context
        self.assertTrue(self.monitor.is_dangerous())

        # Safe
        context = GameContext(health=20.0, nearby_entities=[])
        self.monitor.current_context = context
        self.assertFalse(self.monitor.is_dangerous())

    def test_inventory_check(self):
        """Test inventory checking"""
        context = GameContext(inventory={"wood": 10, "stone": 5})
        self.monitor.current_context = context

        self.assertTrue(self.monitor.has_item("wood", 5))
        self.assertFalse(self.monitor.has_item("wood", 15))
        self.assertFalse(self.monitor.has_item("dirt", 1))


class TestProgressTracker(unittest.TestCase):
    """Test progress tracking"""

    def setUp(self):
        self.tracker = ProgressTracker()

    def test_task_lifecycle(self):
        """Test task start, update, complete cycle"""
        task = Task(
            id="test",
            description="Test task",
            completion_criteria=CompletionCriteria.TIME_BASED,
            expected_duration=50,
            timeout=100
        )

        # Start task
        task.start(0)
        self.assertEqual(task.status, TaskStatus.IN_PROGRESS)

        # Update progress
        task.update_progress(25, 50.0)
        self.assertEqual(task.completion_percentage, 50.0)

        # Complete task
        task.complete(50)
        self.assertEqual(task.status, TaskStatus.COMPLETED)

    def test_inventory_completion(self):
        """Test inventory-based completion detection"""
        task = Task(
            id="gather",
            description="Gather wood",
            completion_criteria=CompletionCriteria.INVENTORY_BASED,
            expected_duration=100,
            timeout=200,
            target_item="wood",
            target_quantity=10
        )

        task.start(0)

        # Not complete yet
        context = GameContext(inventory={"wood": 5})
        is_complete = self.tracker._check_completion(task, context)
        self.assertFalse(is_complete)

        # Now complete
        context = GameContext(inventory={"wood": 15})
        is_complete = self.tracker._check_completion(task, context)
        self.assertTrue(is_complete)

    def test_position_completion(self):
        """Test position-based completion detection"""
        task = Task(
            id="move",
            description="Move to position",
            completion_criteria=CompletionCriteria.POSITION_BASED,
            expected_duration=100,
            timeout=200,
            target_position=(10, 64, 10),
            position_threshold=2.0
        )

        task.start(0)

        # Far away
        context = GameContext(position=(0, 64, 0))
        is_complete = self.tracker._check_completion(task, context)
        self.assertFalse(is_complete)

        # Close enough
        context = GameContext(position=(11, 64, 11))
        is_complete = self.tracker._check_completion(task, context)
        self.assertTrue(is_complete)

    def test_execution_plan(self):
        """Test execution plan management"""
        tasks = [
            Task("task1", "Task 1", CompletionCriteria.TIME_BASED, 50, 100),
            Task("task2", "Task 2", CompletionCriteria.TIME_BASED, 50, 100),
            Task("task3", "Task 3", CompletionCriteria.TIME_BASED, 50, 100),
        ]

        plan = ExecutionPlan(goal="Test goal", tasks=tasks)

        self.assertEqual(plan.current_task_idx, 0)
        self.assertEqual(plan.current_task.id, "task1")
        self.assertFalse(plan.is_complete)

        # Complete tasks
        tasks[0].complete(50)
        plan.next_task()
        self.assertEqual(plan.current_task.id, "task2")

        tasks[1].complete(100)
        plan.next_task()
        self.assertEqual(plan.current_task.id, "task3")

        tasks[2].complete(150)
        self.assertTrue(plan.is_complete)


class TestHierarchicalController(unittest.TestCase):
    """Test hierarchical controller components"""

    def setUp(self):
        # Mock router to avoid network calls
        self.mock_router = Mock()
        self.mock_router.chat_completion = Mock(return_value={
            "choices": [{
                "message": {
                    "content": "1. Step one\n2. Step two\n3. Step three"
                }
            }]
        })

    def test_strategic_planner(self):
        """Test strategic planning"""
        planner = StrategicPlanner(self.mock_router)

        plan = planner.plan("build a house")

        self.assertIsNotNone(plan)
        self.assertEqual(plan.goal, "build a house")
        self.assertGreater(len(plan.steps), 0)

    def test_tactical_planner(self):
        """Test tactical planning"""
        planner = TacticalPlanner(self.mock_router)

        context = GameContext(
            position=(0, 64, 0),
            inventory={"wood": 10}
        )

        action = planner.plan_action("Build a wall", context, 0)

        self.assertIsInstance(action, str)
        self.assertGreater(len(action), 0)

    def test_reactive_controller(self):
        """Test reactive control"""
        controller = ReactiveController(self.mock_router)

        # Emergency situation
        context = GameContext(health=2.0)
        is_emergency, action = controller.check_emergency(context)

        self.assertTrue(is_emergency)
        self.assertIsNotNone(action)

        # Safe situation
        context = GameContext(health=20.0)
        is_emergency, action = controller.check_emergency(context)

        self.assertFalse(is_emergency)
        self.assertIsNone(action)

    @patch('steve1.world_builder.hierarchical_controller.OfflineModelRouter')
    def test_hierarchical_controller_integration(self, mock_router_class):
        """Test full hierarchical controller"""
        mock_router_class.return_value = self.mock_router

        controller = HierarchicalController(
            router=self.mock_router,
            enable_strategic=True,
            enable_reactive=True
        )

        # Mock observation
        obs = {
            'life_stats': {'life': 20.0, 'food': 20.0},
            'location_stats': {
                'pos': {'x': 0, 'y': 64, 'z': 0},
                'yaw': 0,
                'pitch': 0
            },
            'inventory': {},
            'entities': [],
        }

        # Execute goal
        action = controller.execute_goal("build a platform", obs)

        self.assertIsInstance(action, str)
        self.assertGreater(len(action), 0)


class TestIntegration(unittest.TestCase):
    """Integration tests"""

    @patch('steve1.world_builder.hierarchical_controller.OfflineModelRouter')
    def test_full_pipeline(self, mock_router_class):
        """Test full pipeline from goal to action"""
        mock_router = Mock()
        mock_router.chat_completion = Mock(return_value={
            "choices": [{
                "message": {
                    "content": "walk forward"
                }
            }]
        })
        mock_router_class.return_value = mock_router

        controller = HierarchicalController(router=mock_router)

        obs = {
            'life_stats': {'life': 20.0, 'food': 20.0},
            'location_stats': {
                'pos': {'x': 0, 'y': 64, 'z': 0},
                'yaw': 0,
                'pitch': 0
            },
            'inventory': {},
            'entities': [],
        }

        # Execute multiple steps
        for i in range(5):
            action = controller.execute_goal("build a wall", obs)
            self.assertIsInstance(action, str)

        # Check progress
        progress = controller.get_progress_summary()
        self.assertIn('total_steps', progress)
        self.assertEqual(progress['total_steps'], 5)


def run_tests():
    """Run all tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestPromptGenerator))
    suite.addTests(loader.loadTestsFromTestCase(TestWorldStateMonitor))
    suite.addTests(loader.loadTestsFromTestCase(TestProgressTracker))
    suite.addTests(loader.loadTestsFromTestCase(TestHierarchicalController))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
