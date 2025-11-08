"""Compatibility layer for modern Python environments.

This module provides compatibility shims for legacy dependencies:
- gym → gymnasium migration
- gym3 types → native Python types
"""

from steve1.compat.gym_shim import (
    DictType,
    gym,
    spaces,
    USING_GYMNASIUM,
)

__all__ = [
    "DictType",
    "gym",
    "spaces",
    "USING_GYMNASIUM",
]
