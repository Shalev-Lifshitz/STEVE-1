"""
Offline Models Integration for STEVE-1

Provides local model inference for STEVE-1 agent without external API dependencies.
"""

from .model_router import (
    OfflineModelRouter,
    OpenAICompatibleWrapper,
    ModelRegistry,
    TaskType,
    create_offline_client
)

from .steve1_adapter import (
    STEVE1OfflineAdapter,
    create_steve1_offline_agent
)

__all__ = [
    "OfflineModelRouter",
    "OpenAICompatibleWrapper",
    "ModelRegistry",
    "TaskType",
    "create_offline_client",
    "STEVE1OfflineAdapter",
    "create_steve1_offline_agent"
]
