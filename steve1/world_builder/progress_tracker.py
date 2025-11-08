"""
Progress Tracker for STEVE-1 World Builder

Monitors task execution progress and detects completion/failures.
"""

import logging
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum

from steve1.world_builder.state_monitor import GameContext

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """Task execution status"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    STUCK = "stuck"
    TIMEOUT = "timeout"


class CompletionCriteria(Enum):
    """How to detect task completion"""
    INVENTORY_BASED = "inventory"  # Check inventory for items
    POSITION_BASED = "position"    # Check if position reached
    TIME_BASED = "time"             # Complete after N steps
    VISION_BASED = "vision"         # Use vision to verify (future)
    MANUAL = "manual"               # Manually marked complete


@dataclass
class Task:
    """Represents a single task to execute"""
    id: str
    description: str
    completion_criteria: CompletionCriteria
    expected_duration: int  # steps
    timeout: int  # steps
    status: TaskStatus = TaskStatus.PENDING

    # Completion criteria parameters
    target_item: Optional[str] = None
    target_quantity: Optional[int] = None
    target_position: Optional[tuple] = None
    position_threshold: float = 2.0  # blocks

    # Progress tracking
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    start_step: int = 0
    current_step: int = 0
    completion_percentage: float = 0.0

    # Error tracking
    error_count: int = 0
    last_error: Optional[str] = None

    def start(self, step: int):
        """Mark task as started"""
        self.status = TaskStatus.IN_PROGRESS
        self.start_time = time.time()
        self.start_step = step
        self.current_step = step

    def complete(self, step: int):
        """Mark task as completed"""
        self.status = TaskStatus.COMPLETED
        self.end_time = time.time()
        self.current_step = step
        self.completion_percentage = 100.0

    def fail(self, step: int, reason: str):
        """Mark task as failed"""
        self.status = TaskStatus.FAILED
        self.end_time = time.time()
        self.current_step = step
        self.last_error = reason
        self.error_count += 1

    def update_progress(self, step: int, percentage: float):
        """Update progress"""
        self.current_step = step
        self.completion_percentage = min(100.0, max(0.0, percentage))

    @property
    def elapsed_steps(self) -> int:
        """Steps elapsed since start"""
        return self.current_step - self.start_step

    @property
    def elapsed_time(self) -> float:
        """Time elapsed since start (seconds)"""
        if not self.start_time:
            return 0.0
        end = self.end_time or time.time()
        return end - self.start_time

    @property
    def is_timeout(self) -> bool:
        """Check if task has timed out"""
        return self.elapsed_steps > self.timeout


@dataclass
class ExecutionPlan:
    """Complete execution plan with tasks"""
    goal: str
    tasks: List[Task] = field(default_factory=list)
    current_task_idx: int = 0

    @property
    def current_task(self) -> Optional[Task]:
        """Get current task"""
        if 0 <= self.current_task_idx < len(self.tasks):
            return self.tasks[self.current_task_idx]
        return None

    @property
    def is_complete(self) -> bool:
        """Check if all tasks completed"""
        return all(t.status == TaskStatus.COMPLETED for t in self.tasks)

    @property
    def completion_percentage(self) -> float:
        """Overall completion percentage"""
        if not self.tasks:
            return 0.0
        completed = sum(1 for t in self.tasks if t.status == TaskStatus.COMPLETED)
        return (completed / len(self.tasks)) * 100.0

    def next_task(self) -> Optional[Task]:
        """Move to next task"""
        self.current_task_idx += 1
        return self.current_task


class ProgressTracker:
    """
    Track execution progress for world-building tasks

    Monitors task completion, detects failures, and provides progress metrics.
    """

    def __init__(self):
        """Initialize progress tracker"""
        self.plan: Optional[ExecutionPlan] = None
        self.step_count = 0
        self.stuck_threshold = 20  # steps without progress
        self.last_progress_step = 0

    def start_plan(self, plan: ExecutionPlan):
        """Start tracking a new execution plan"""
        self.plan = plan
        self.step_count = 0
        self.last_progress_step = 0

        # Start first task
        if plan.current_task:
            plan.current_task.start(self.step_count)
            logger.info(f"Started plan: {plan.goal}")
            logger.info(f"First task: {plan.current_task.description}")

    def update(
        self,
        context: GameContext,
        force_completion: bool = False
    ) -> TaskStatus:
        """
        Update progress based on current context

        Args:
            context: Current game context
            force_completion: Force current task to complete

        Returns:
            Current task status
        """
        if not self.plan or not self.plan.current_task:
            return TaskStatus.COMPLETED

        self.step_count += 1
        task = self.plan.current_task

        # Update task step
        task.current_step = self.step_count

        # Check for timeout
        if task.is_timeout:
            task.fail(self.step_count, "Task timeout")
            logger.warning(f"Task timeout: {task.description}")
            return TaskStatus.TIMEOUT

        # Force completion if requested
        if force_completion:
            task.complete(self.step_count)
            logger.info(f"Task manually completed: {task.description}")
            return TaskStatus.COMPLETED

        # Check completion criteria
        is_complete = self._check_completion(task, context)

        if is_complete:
            task.complete(self.step_count)
            logger.info(f"Task completed: {task.description}")
            self.last_progress_step = self.step_count

            # Move to next task
            next_task = self.plan.next_task()
            if next_task:
                next_task.start(self.step_count)
                logger.info(f"Starting next task: {next_task.description}")

            return TaskStatus.COMPLETED

        # Update progress estimation
        progress = self._estimate_progress(task, context)
        task.update_progress(self.step_count, progress)

        # Check if stuck
        if self._is_stuck(task):
            task.status = TaskStatus.STUCK
            logger.warning(f"Task stuck: {task.description}")
            return TaskStatus.STUCK

        return task.status

    def _check_completion(self, task: Task, context: GameContext) -> bool:
        """Check if task is complete based on criteria"""

        if task.completion_criteria == CompletionCriteria.INVENTORY_BASED:
            # Check if target item is in inventory
            if task.target_item and task.target_quantity:
                has_item = context.inventory.get(task.target_item, 0) >= task.target_quantity
                if has_item:
                    logger.debug(
                        f"Inventory criteria met: {task.target_item} "
                        f"({context.inventory.get(task.target_item, 0)}/{task.target_quantity})"
                    )
                return has_item

        elif task.completion_criteria == CompletionCriteria.POSITION_BASED:
            # Check if reached target position
            if task.target_position:
                current_pos = context.position
                target_pos = task.target_position

                distance = (
                    (current_pos[0] - target_pos[0]) ** 2 +
                    (current_pos[1] - target_pos[1]) ** 2 +
                    (current_pos[2] - target_pos[2]) ** 2
                ) ** 0.5

                reached = distance <= task.position_threshold
                if reached:
                    logger.debug(
                        f"Position criteria met: distance={distance:.2f} "
                        f"(threshold={task.position_threshold})"
                    )
                return reached

        elif task.completion_criteria == CompletionCriteria.TIME_BASED:
            # Complete after expected duration
            completed = task.elapsed_steps >= task.expected_duration
            if completed:
                logger.debug(
                    f"Time criteria met: {task.elapsed_steps}/{task.expected_duration} steps"
                )
            return completed

        elif task.completion_criteria == CompletionCriteria.VISION_BASED:
            # Future: use vision model to verify completion
            logger.warning("Vision-based completion not yet implemented")
            return False

        elif task.completion_criteria == CompletionCriteria.MANUAL:
            # Must be manually marked complete
            return False

        return False

    def _estimate_progress(self, task: Task, context: GameContext) -> float:
        """Estimate task completion percentage"""

        if task.completion_criteria == CompletionCriteria.INVENTORY_BASED:
            if task.target_item and task.target_quantity:
                current = context.inventory.get(task.target_item, 0)
                return min(100.0, (current / task.target_quantity) * 100.0)

        elif task.completion_criteria == CompletionCriteria.POSITION_BASED:
            if task.target_position:
                # Estimate based on distance traveled
                # Note: This assumes starting position was tracked
                current_pos = context.position
                target_pos = task.target_position

                distance = (
                    (current_pos[0] - target_pos[0]) ** 2 +
                    (current_pos[1] - target_pos[1]) ** 2 +
                    (current_pos[2] - target_pos[2]) ** 2
                ) ** 0.5

                # Simple estimate: inverse of distance
                if distance < 1.0:
                    return 90.0
                else:
                    return max(0.0, 100.0 - (distance * 10))

        elif task.completion_criteria == CompletionCriteria.TIME_BASED:
            if task.expected_duration > 0:
                return (task.elapsed_steps / task.expected_duration) * 100.0

        # Default: linear progress based on time
        if task.expected_duration > 0:
            return min(100.0, (task.elapsed_steps / task.expected_duration) * 100.0)

        return 0.0

    def _is_stuck(self, task: Task) -> bool:
        """Detect if task is stuck"""
        # No progress for N steps
        steps_since_progress = self.step_count - self.last_progress_step
        return steps_since_progress > self.stuck_threshold

    def mark_current_complete(self):
        """Manually mark current task as complete"""
        if self.plan and self.plan.current_task:
            task = self.plan.current_task
            task.complete(self.step_count)
            logger.info(f"Task manually completed: {task.description}")

            # Move to next task
            next_task = self.plan.next_task()
            if next_task:
                next_task.start(self.step_count)
                logger.info(f"Starting next task: {next_task.description}")

    def get_progress_summary(self) -> Dict:
        """Get progress summary"""
        if not self.plan:
            return {"status": "no_plan"}

        current_task = self.plan.current_task
        return {
            "goal": self.plan.goal,
            "total_tasks": len(self.plan.tasks),
            "completed_tasks": sum(1 for t in self.plan.tasks if t.status == TaskStatus.COMPLETED),
            "current_task": current_task.description if current_task else "None",
            "current_task_progress": current_task.completion_percentage if current_task else 0.0,
            "overall_progress": self.plan.completion_percentage,
            "is_complete": self.plan.is_complete,
            "total_steps": self.step_count,
        }

    def get_metrics(self) -> Dict:
        """Get tracking metrics"""
        metrics = {
            "total_steps": self.step_count,
            "has_active_plan": self.plan is not None,
        }

        if self.plan:
            metrics.update({
                "total_tasks": len(self.plan.tasks),
                "completed_tasks": sum(1 for t in self.plan.tasks if t.status == TaskStatus.COMPLETED),
                "failed_tasks": sum(1 for t in self.plan.tasks if t.status == TaskStatus.FAILED),
                "overall_progress": self.plan.completion_percentage,
            })

        return metrics

    def reset(self):
        """Reset tracker state"""
        self.plan = None
        self.step_count = 0
        self.last_progress_step = 0
        logger.info("Progress tracker reset")
