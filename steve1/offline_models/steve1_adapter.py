"""
STEVE-1 Offline Model Adapter

Integrates offline local models with STEVE-1 agent for decision making
and action planning without external API dependencies.
"""

import logging
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from steve1.offline_models.model_router import (
    OfflineModelRouter,
    TaskType,
    ModelRegistry
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GameContext:
    """Game context for decision making"""
    inventory: Dict[str, int]
    health: float
    hunger: float
    position: Tuple[float, float, float]
    nearby_entities: List[str]
    time_of_day: str
    biome: str


class STEVE1OfflineAdapter:
    """
    Adapter for integrating offline models with STEVE-1 agent

    Provides three-layer decision making:
    1. Reactive Layer (Celeste): Fast, immediate responses (<100ms)
    2. Tactical Layer (Nemotron): Action planning and tool use
    3. Strategic Layer (Hermes): Long-term reasoning and goal selection
    """

    def __init__(
        self,
        router: Optional[OfflineModelRouter] = None,
        enable_strategic: bool = True,
        strategic_interval: int = 100,  # Run strategic every N steps
        enable_caching: bool = True
    ):
        """
        Initialize STEVE-1 offline adapter

        Args:
            router: Model router instance (creates default if None)
            enable_strategic: Whether to use strategic planning layer
            strategic_interval: How often to run strategic planning (steps)
            enable_caching: Enable response caching
        """
        self.router = router or OfflineModelRouter(
            primary_model="nemotron",
            fallback_chain=["hermes", "celeste"],
            enable_caching=enable_caching
        )

        self.enable_strategic = enable_strategic
        self.strategic_interval = strategic_interval
        self.step_count = 0

        # State tracking
        self.current_goal: Optional[str] = None
        self.current_plan: List[str] = []
        self.plan_step: int = 0

    def decide_action(
        self,
        observation: Dict,
        goal_text: str,
        context: Optional[GameContext] = None,
        force_strategic: bool = False
    ) -> Tuple[str, Dict]:
        """
        Decide next action using multi-layer reasoning

        Args:
            observation: Game observation (POV, inventory, etc)
            goal_text: Current goal description
            context: Optional game context for better decisions
            force_strategic: Force strategic planning this step

        Returns:
            Tuple of (action_description, action_metadata)
        """
        self.step_count += 1

        # Layer 1: Check if we need strategic planning
        needs_strategic = (
            force_strategic or
            self.current_goal != goal_text or
            self.step_count % self.strategic_interval == 0 or
            not self.current_plan
        )

        if needs_strategic and self.enable_strategic:
            self._run_strategic_planning(goal_text, context)

        # Layer 2: Tactical action planning (Nemotron)
        action_description = self._plan_tactical_action(
            observation,
            goal_text,
            context
        )

        # Layer 3: Reactive adjustments (Celeste) - for emergency situations
        if self._is_emergency(observation, context):
            action_description = self._get_reactive_action(
                observation,
                context
            )

        # Update plan progress
        if self.current_plan and self.plan_step < len(self.current_plan):
            self.plan_step += 1

        metadata = {
            "layer": "tactical",
            "goal": self.current_goal,
            "plan_progress": f"{self.plan_step}/{len(self.current_plan)}",
            "step": self.step_count
        }

        return action_description, metadata

    def _run_strategic_planning(
        self,
        goal_text: str,
        context: Optional[GameContext]
    ):
        """Run strategic planning to generate high-level plan"""
        logger.info(f"Running strategic planning for goal: {goal_text}")

        # Build strategic planning prompt
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strategic planner for a Minecraft agent. "
                    "Generate a high-level plan to achieve the goal. "
                    "Respond with a numbered list of 3-7 key steps."
                )
            },
            {
                "role": "user",
                "content": self._build_strategic_prompt(goal_text, context)
            }
        ]

        # Use Hermes for strategic reasoning
        try:
            response = self.router.chat_completion(
                messages=messages,
                task_type=TaskType.STRATEGIC,
                temperature=0.7,
                max_tokens=512
            )

            plan_text = response["choices"][0]["message"]["content"]
            self.current_plan = self._parse_plan(plan_text)
            self.current_goal = goal_text
            self.plan_step = 0

            logger.info(f"Generated plan: {self.current_plan}")

        except Exception as e:
            logger.error(f"Strategic planning failed: {e}")
            # Fall back to simple plan
            self.current_plan = [goal_text]
            self.plan_step = 0

    def _plan_tactical_action(
        self,
        observation: Dict,
        goal_text: str,
        context: Optional[GameContext]
    ) -> str:
        """Plan specific action using Nemotron"""

        # Get current step from plan
        current_step = (
            self.current_plan[min(self.plan_step, len(self.current_plan) - 1)]
            if self.current_plan
            else goal_text
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an action planner for a Minecraft agent. "
                    "Given the current goal step, suggest ONE specific action. "
                    "Respond with a single short action description (max 10 words)."
                )
            },
            {
                "role": "user",
                "content": self._build_tactical_prompt(
                    current_step,
                    observation,
                    context
                )
            }
        ]

        try:
            response = self.router.chat_completion(
                messages=messages,
                task_type=TaskType.ACTION_PLANNING,
                temperature=0.5,
                max_tokens=64
            )

            action = response["choices"][0]["message"]["content"].strip()
            return action

        except Exception as e:
            logger.error(f"Tactical planning failed: {e}")
            # Fallback to simple action
            return "continue forward"

    def _get_reactive_action(
        self,
        observation: Dict,
        context: Optional[GameContext]
    ) -> str:
        """Get fast reactive action using Celeste"""

        messages = [
            {
                "role": "system",
                "content": "Emergency action needed. Respond with ONE word action."
            },
            {
                "role": "user",
                "content": self._build_reactive_prompt(observation, context)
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

    def _is_emergency(
        self,
        observation: Dict,
        context: Optional[GameContext]
    ) -> bool:
        """Check if emergency action is needed"""
        if not context:
            return False

        # Check for low health
        if context.health < 4.0:
            return True

        # Check for dangerous entities nearby
        dangerous = ["zombie", "skeleton", "creeper", "spider"]
        if any(e in context.nearby_entities for e in dangerous):
            return True

        return False

    def _build_strategic_prompt(
        self,
        goal_text: str,
        context: Optional[GameContext]
    ) -> str:
        """Build prompt for strategic planning"""
        prompt = f"Goal: {goal_text}\n\n"

        if context:
            prompt += f"Current Context:\n"
            prompt += f"- Health: {context.health}\n"
            prompt += f"- Biome: {context.biome}\n"
            prompt += f"- Time: {context.time_of_day}\n\n"

        prompt += "Generate a step-by-step plan:"
        return prompt

    def _build_tactical_prompt(
        self,
        current_step: str,
        observation: Dict,
        context: Optional[GameContext]
    ) -> str:
        """Build prompt for tactical action planning"""
        prompt = f"Current step: {current_step}\n\n"

        if context:
            prompt += f"Inventory: {list(context.inventory.keys())[:5]}\n"
            prompt += f"Nearby: {context.nearby_entities[:3]}\n\n"

        prompt += "Next action:"
        return prompt

    def _build_reactive_prompt(
        self,
        observation: Dict,
        context: Optional[GameContext]
    ) -> str:
        """Build prompt for reactive action"""
        if not context:
            return "Emergency!"

        prompt = f"Health: {context.health} | Enemies: {context.nearby_entities[:2]}"
        return prompt

    def _parse_plan(self, plan_text: str) -> List[str]:
        """Parse numbered plan into list of steps"""
        steps = []
        for line in plan_text.split('\n'):
            line = line.strip()
            # Match numbered lists (1. , 1) , 1: , etc)
            if line and any(line.startswith(f"{i}") for i in range(1, 10)):
                # Remove number and punctuation
                step = line.split('.', 1)[-1].split(')', 1)[-1].split(':', 1)[-1]
                step = step.strip()
                if step:
                    steps.append(step)

        return steps if steps else ["Follow the goal"]

    def get_metrics(self) -> Dict:
        """Get adapter and router metrics"""
        metrics = {
            "adapter": {
                "total_steps": self.step_count,
                "current_goal": self.current_goal,
                "plan_steps": len(self.current_plan),
                "plan_progress": self.plan_step
            },
            "router": self.router.get_metrics()
        }
        return metrics

    def reset(self):
        """Reset adapter state"""
        self.step_count = 0
        self.current_goal = None
        self.current_plan = []
        self.plan_step = 0
        logger.info("Adapter state reset")


def create_steve1_offline_agent(
    enable_strategic: bool = True,
    strategic_interval: int = 100,
    primary_model: str = "nemotron",
    **router_kwargs
) -> STEVE1OfflineAdapter:
    """
    Create STEVE-1 offline adapter with custom configuration

    Args:
        enable_strategic: Enable strategic planning layer
        strategic_interval: Steps between strategic planning
        primary_model: Primary model to use
        **router_kwargs: Additional router configuration

    Returns:
        Configured STEVE1OfflineAdapter
    """
    router = OfflineModelRouter(
        primary_model=primary_model,
        **router_kwargs
    )

    adapter = STEVE1OfflineAdapter(
        router=router,
        enable_strategic=enable_strategic,
        strategic_interval=strategic_interval
    )

    logger.info("STEVE-1 offline adapter created successfully")
    return adapter
