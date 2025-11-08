"""
STEVE-1 World Builder Module

Hierarchical control system for complex Minecraft world-building tasks.
Integrates offline language models with STEVE-1 execution capabilities.
"""

from steve1.world_builder.prompt_generator import PromptGenerator, PromptTemplate
from steve1.world_builder.state_monitor import WorldStateMonitor, GameContext
from steve1.world_builder.progress_tracker import ProgressTracker, TaskStatus
from steve1.world_builder.hierarchical_controller import (
    HierarchicalController,
    StrategicPlanner,
    TacticalPlanner,
    ReactiveController
)

# Import WorldBuilder only when needed to avoid dependency issues
def _lazy_import_world_builder():
    from steve1.world_builder.world_builder import WorldBuilder
    return WorldBuilder

__all__ = [
    'PromptGenerator',
    'PromptTemplate',
    'WorldStateMonitor',
    'GameContext',
    'ProgressTracker',
    'TaskStatus',
    'HierarchicalController',
    'StrategicPlanner',
    'TacticalPlanner',
    'ReactiveController',
]

# Make WorldBuilder available but lazy-loaded
def __getattr__(name):
    if name == 'WorldBuilder':
        return _lazy_import_world_builder()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
