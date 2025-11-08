"""
Hierarchical Controller for STEVE-1 World Builder

Integrates strategic, tactical, and reactive layers for intelligent
world-building task execution.
"""

import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from steve1.offline_models.model_router import (
    OfflineModelRouter,
    TaskType,
    ModelRegistry
)
from steve1.world_builder.state_monitor import WorldStateMonitor, GameContext
from steve1.world_builder.progress_tracker import (
    ProgressTracker,
    ExecutionPlan,
    Task,
    TaskStatus,
    CompletionCriteria
)
from steve1.world_builder.prompt_generator import PromptGenerator

logger = logging.getLogger(__name__)


@dataclass
class StrategicPlan:
    """Strategic plan with high-level steps"""
    goal: str
    steps: List[str]
    estimated_duration: int  # total steps


class StrategicPlanner:
    """
    Strategic planning layer using DeepHermes

    Decomposes high-level goals into sequences of sub-tasks.
    """

    def __init__(self, router: OfflineModelRouter):
        """Initialize strategic planner"""
        self.router = router

    def plan(self, goal: str, context: Optional[GameContext] = None) -> StrategicPlan:
        """
        Generate strategic plan for goal

        Args:
            goal: High-level goal to achieve
            context: Optional game context for better planning

        Returns:
            StrategicPlan with ordered steps
        """
        logger.info(f"Generating strategic plan for: {goal}")

        # Build planning prompt
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strategic planner for a Minecraft agent. "
                    "Generate a numbered list of 3-7 high-level steps to achieve the goal. "
                    "Each step should be clear and actionable. "
                    "Respond ONLY with the numbered list, no extra text."
                )
            },
            {
                "role": "user",
                "content": self._build_planning_prompt(goal, context)
            }
        ]

        try:
            # Use Hermes for strategic reasoning
            response = self.router.chat_completion(
                messages=messages,
                task_type=TaskType.STRATEGIC,
                temperature=0.7,
                max_tokens=512
            )

            plan_text = response["choices"][0]["message"]["content"]
            steps = self._parse_steps(plan_text)

            # Estimate duration (rough heuristic: 100 steps per task)
            estimated_duration = len(steps) * 100

            plan = StrategicPlan(
                goal=goal,
                steps=steps,
                estimated_duration=estimated_duration
            )

            logger.info(f"Strategic plan generated with {len(steps)} steps")
            for i, step in enumerate(steps, 1):
                logger.info(f"  {i}. {step}")

            return plan

        except Exception as e:
            logger.error(f"Strategic planning failed: {e}")
            # Fallback to simple single-step plan
            return StrategicPlan(
                goal=goal,
                steps=[goal],
                estimated_duration=100
            )

    def _build_planning_prompt(self, goal: str, context: Optional[GameContext]) -> str:
        """Build prompt for strategic planning"""
        prompt = f"Goal: {goal}\n\n"

        if context:
            prompt += "Current Context:\n"
            prompt += f"- Health: {context.health}/20\n"
            prompt += f"- Inventory: {', '.join(list(context.inventory.keys())[:5]) or 'empty'}\n"
            prompt += f"- Position: ({context.position[0]:.1f}, {context.position[1]:.1f}, {context.position[2]:.1f})\n"
            prompt += f"- Nearby: {', '.join(context.nearby_entities[:3]) or 'none'}\n\n"

        prompt += "Generate a step-by-step plan (3-7 steps):"
        return prompt

    def _parse_steps(self, plan_text: str) -> List[str]:
        """Parse numbered steps from plan text"""
        steps = []
        for line in plan_text.split('\n'):
            line = line.strip()
            # Match numbered lists (1. , 1) , 1: , etc)
            if line and any(line.startswith(f"{i}") for i in range(1, 20)):
                # Remove number and punctuation
                step = line.split('.', 1)[-1].split(')', 1)[-1].split(':', 1)[-1]
                step = step.strip()
                if step and len(step) > 5:  # Filter out too-short steps
                    steps.append(step)

        return steps if steps else ["Complete the goal"]


class TacticalPlanner:
    """
    Tactical planning layer using Nemotron

    Converts strategic steps into specific STEVE-1 actions.
    """

    def __init__(self, router: OfflineModelRouter):
        """Initialize tactical planner"""
        self.router = router
        self.prompt_generator = PromptGenerator()

    def plan_action(
        self,
        strategic_step: str,
        context: GameContext,
        step_number: int = 0
    ) -> str:
        """
        Generate specific action for strategic step

        Args:
            strategic_step: Current strategic step to execute
            context: Current game context
            step_number: Which sub-step within this strategic step

        Returns:
            STEVE-1-compatible action prompt
        """
        logger.debug(f"Planning tactical action for: {strategic_step}")

        # Build tactical planning prompt
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an action planner for a Minecraft agent. "
                    "Given the current goal step, suggest ONE specific action. "
                    "Respond with a single short action description (max 10 words). "
                    "Use simple action verbs: walk, place, break, gather, build, look."
                )
            },
            {
                "role": "user",
                "content": self._build_tactical_prompt(strategic_step, context, step_number)
            }
        ]

        try:
            # Use Nemotron for tactical planning
            response = self.router.chat_completion(
                messages=messages,
                task_type=TaskType.ACTION_PLANNING,
                temperature=0.5,
                max_tokens=64
            )

            action_description = response["choices"][0]["message"]["content"].strip()

            # Convert to STEVE-1 prompt using prompt generator
            steve1_prompt = self.prompt_generator.generate_from_description(
                action_description,
                context={"inventory": context.inventory}
            )

            logger.debug(f"Tactical action: {steve1_prompt}")
            return steve1_prompt

        except Exception as e:
            logger.error(f"Tactical planning failed: {e}")
            # Fallback to simple prompt generation
            return self.prompt_generator.generate_from_description(
                strategic_step,
                context={"inventory": context.inventory}
            )

    def _build_tactical_prompt(
        self,
        strategic_step: str,
        context: GameContext,
        step_number: int
    ) -> str:
        """Build prompt for tactical planning"""
        prompt = f"Goal step: {strategic_step}\n"
        prompt += f"Sub-step number: {step_number}\n\n"

        prompt += "Current state:\n"
        prompt += f"- Position: ({context.position[0]:.1f}, {context.position[1]:.1f}, {context.position[2]:.1f})\n"
        prompt += f"- Health: {context.health}/20\n"
        prompt += f"- Inventory: {', '.join(list(context.inventory.keys())[:5]) or 'empty'}\n"

        if context.nearby_entities:
            prompt += f"- Nearby: {', '.join(context.nearby_entities[:3])}\n"

        prompt += "\nNext action (one simple action):"
        return prompt


class ReactiveController:
    """
    Reactive control layer using Celeste

    Provides fast emergency responses and real-time adjustments.
    """

    def __init__(self, router: OfflineModelRouter):
        """Initialize reactive controller"""
        self.router = router

    def check_emergency(self, context: GameContext) -> Tuple[bool, Optional[str]]:
        """
        Check if emergency action is needed

        Args:
            context: Current game context

        Returns:
            Tuple of (is_emergency, emergency_action)
        """
        # Fast rule-based emergency detection
        if context.health < 4.0:
            return True, "run away from danger"

        if context.is_in_lava:
            return True, "jump and sprint away from lava"

        dangerous_mobs = ["zombie", "skeleton", "creeper", "spider", "enderman"]
        if any(mob in context.nearby_entities for mob in dangerous_mobs):
            # Close range: react immediately
            return True, "sprint away from hostile mob"

        return False, None

    def get_reactive_action(self, context: GameContext) -> str:
        """
        Get fast reactive action using rule-based logic or Celeste

        Args:
            context: Current game context

        Returns:
            Immediate action to take
        """
        # Fast rule-based reactions for critical situations
        if context.is_in_lava:
            return "jump and place water bucket"

        if context.health < 2.0:
            return "sprint away and eat food"

        # For less critical situations, use Celeste
        messages = [
            {
                "role": "system",
                "content": "Emergency! Respond with ONE action word: sprint, jump, attack, or retreat."
            },
            {
                "role": "user",
                "content": f"Health: {context.health}, Enemies: {context.nearby_entities[:2]}"
            }
        ]

        try:
            response = self.router.chat_completion(
                messages=messages,
                task_type=TaskType.REACTIVE,
                temperature=0.3,
                max_tokens=16
            )
            return response["choices"][0]["message"]["content"].strip()

        except Exception as e:
            logger.error(f"Reactive action failed: {e}")
            return "jump"  # Safe default


class HierarchicalController:
    """
    Main hierarchical controller integrating all layers

    Coordinates strategic planning, tactical execution, and reactive control.
    """

    def __init__(
        self,
        router: Optional[OfflineModelRouter] = None,
        enable_strategic: bool = True,
        strategic_interval: int = 100,
        enable_reactive: bool = True
    ):
        """
        Initialize hierarchical controller

        Args:
            router: Model router (creates default if None)
            enable_strategic: Enable strategic planning layer
            strategic_interval: Steps between strategic replanning
            enable_reactive: Enable reactive control layer
        """
        # Initialize router
        self.router = router or OfflineModelRouter(
            primary_model="nemotron",
            fallback_chain=["hermes", "celeste"]
        )

        # Initialize layers
        self.strategic = StrategicPlanner(self.router)
        self.tactical = TacticalPlanner(self.router)
        self.reactive = ReactiveController(self.router)

        # Initialize monitoring components
        self.state_monitor = WorldStateMonitor()
        self.progress_tracker = ProgressTracker()

        # Configuration
        self.enable_strategic = enable_strategic
        self.strategic_interval = strategic_interval
        self.enable_reactive = enable_reactive

        # State
        self.current_goal: Optional[str] = None
        self.current_plan: Optional[StrategicPlan] = None
        self.step_count = 0
        self.sub_step_count = 0

        logger.info("Hierarchical controller initialized")

    def execute_goal(
        self,
        goal: str,
        initial_observation: Dict
    ) -> str:
        """
        Execute a single step toward goal

        Args:
            goal: High-level goal to achieve
            initial_observation: Current observation from environment

        Returns:
            STEVE-1 action prompt to execute
        """
        self.step_count += 1

        # Update world state
        context = self.state_monitor.update(initial_observation)

        # Check if we need new strategic plan
        if self._needs_strategic_planning(goal):
            self._run_strategic_planning(goal, context)

        # Check for emergencies (reactive layer)
        if self.enable_reactive:
            is_emergency, emergency_action = self.reactive.check_emergency(context)
            if is_emergency and emergency_action:
                logger.warning(f"Emergency detected! Action: {emergency_action}")
                return emergency_action

        # Get current strategic step
        current_step = self._get_current_strategic_step()

        # Generate tactical action
        action_prompt = self.tactical.plan_action(
            current_step,
            context,
            self.sub_step_count
        )

        self.sub_step_count += 1

        # Update progress (if we have an execution plan)
        if self.progress_tracker.plan:
            self.progress_tracker.update(context)

        return action_prompt

    def _needs_strategic_planning(self, goal: str) -> bool:
        """Check if strategic planning is needed"""
        # Goal changed
        if goal != self.current_goal:
            return True

        # No current plan
        if not self.current_plan:
            return True

        # Periodic replanning
        if self.enable_strategic and self.step_count % self.strategic_interval == 0:
            return True

        # Plan completed
        if self.progress_tracker.plan and self.progress_tracker.plan.is_complete:
            return True

        return False

    def _run_strategic_planning(self, goal: str, context: GameContext):
        """Run strategic planning and update execution plan"""
        logger.info(f"Running strategic planning for: {goal}")

        # Generate strategic plan
        strategic_plan = self.strategic.plan(goal, context)

        self.current_goal = goal
        self.current_plan = strategic_plan
        self.sub_step_count = 0

        # Create execution plan for progress tracking
        tasks = []
        for i, step in enumerate(strategic_plan.steps):
            task = Task(
                id=f"task_{i}",
                description=step,
                completion_criteria=CompletionCriteria.TIME_BASED,
                expected_duration=50,  # steps per task
                timeout=200  # max steps before timeout
            )
            tasks.append(task)

        execution_plan = ExecutionPlan(goal=goal, tasks=tasks)
        self.progress_tracker.start_plan(execution_plan)

    def _get_current_strategic_step(self) -> str:
        """Get current strategic step to execute"""
        if not self.current_plan or not self.current_plan.steps:
            return self.current_goal or "continue"

        # Get step from progress tracker
        if self.progress_tracker.plan and self.progress_tracker.plan.current_task:
            return self.progress_tracker.plan.current_task.description

        # Fallback to first step
        return self.current_plan.steps[0]

    def get_progress_summary(self) -> Dict:
        """Get execution progress summary"""
        summary = self.progress_tracker.get_progress_summary()
        summary.update({
            "total_steps": self.step_count,
            "current_goal": self.current_goal,
            "strategic_plan": self.current_plan.steps if self.current_plan else [],
        })
        return summary

    def get_metrics(self) -> Dict:
        """Get controller metrics"""
        return {
            "controller": {
                "total_steps": self.step_count,
                "sub_steps": self.sub_step_count,
                "current_goal": self.current_goal,
            },
            "state_monitor": self.state_monitor.get_metrics(),
            "progress_tracker": self.progress_tracker.get_metrics(),
            "router": self.router.get_metrics()
        }

    def reset(self):
        """Reset controller state"""
        self.current_goal = None
        self.current_plan = None
        self.step_count = 0
        self.sub_step_count = 0
        self.state_monitor.reset()
        self.progress_tracker.reset()
        logger.info("Hierarchical controller reset")
