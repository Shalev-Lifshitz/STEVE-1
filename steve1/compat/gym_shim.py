"""Gymnasium compatibility shim for legacy gym code.

This module provides a transparent compatibility layer that allows STEVE-1
to work with both legacy gym (0.19) and modern gymnasium (0.29+).

The shim automatically detects which library is available and provides
a unified interface. This enables gradual migration to gymnasium while
maintaining backward compatibility.

Usage:
    from steve1.compat.gym_shim import gym, spaces, DictType

    # Use as normal - works with both gym and gymnasium
    env = gym.make("MineRL-...")
    action_space = spaces.Dict({
        "camera": spaces.Box(...),
        "buttons": spaces.Discrete(...)
    })
"""

from typing import Any

# Try to import gymnasium first (modern, maintained)
# Fall back to gym if gymnasium is not available
try:
    import gymnasium as gym
    from gymnasium import spaces
    from gymnasium.spaces import Space

    USING_GYMNASIUM = True
    GYM_VERSION = "gymnasium"

except ImportError:
    try:
        import gym  # type: ignore[no-redef]
        from gym import spaces  # type: ignore[no-redef]
        from gym.spaces import Space  # type: ignore[no-redef]

        USING_GYMNASIUM = False
        GYM_VERSION = "gym"

    except ImportError as e:
        raise ImportError(
            "Neither gymnasium nor gym is installed. "
            "Install gymnasium with: pip install gymnasium>=0.29.0"
        ) from e


# gym3.types.DictType replacement
# gym3 is unmaintained and incompatible with modern Python
# We replace it with a simple dict-based type definition
class DictType:
    """Replacement for gym3.types.DictType.

    This class mimics the interface of gym3.types.DictType but uses
    standard Python types internally. It's used for defining hierarchical
    action spaces in the VPT agent.

    Args:
        **spaces: Keyword arguments mapping names to space definitions

    Example:
        action_space = DictType(
            buttons=spaces.MultiBinary(8),
            camera=spaces.MultiDiscrete([11, 11])
        )
    """

    def __init__(self, **space_dict: dict[str, Any]) -> None:
        """Initialize DictType with space definitions.

        Args:
            **space_dict: Keyword arguments mapping action names to spaces
        """
        self.spaces = space_dict
        self._keys = list(space_dict.keys())

    def __getitem__(self, key: str) -> Any:
        """Get space by key.

        Args:
            key: Space name

        Returns:
            Space definition for the given key

        Raises:
            KeyError: If key is not in spaces
        """
        return self.spaces[key]

    def keys(self) -> list[str]:
        """Get list of space names.

        Returns:
            List of space names
        """
        return self._keys

    def values(self) -> list[Any]:
        """Get list of space definitions.

        Returns:
            List of space definitions
        """
        return [self.spaces[k] for k in self._keys]

    def items(self) -> list[tuple[str, Any]]:
        """Get list of (name, space) tuples.

        Returns:
            List of (name, space) tuples
        """
        return [(k, self.spaces[k]) for k in self._keys]

    def __repr__(self) -> str:
        """String representation.

        Returns:
            String representation of the DictType
        """
        spaces_repr = ", ".join(f"{k}={v!r}" for k, v in self.items())
        return f"DictType({spaces_repr})"

    def __len__(self) -> int:
        """Number of spaces.

        Returns:
            Number of spaces in this DictType
        """
        return len(self._keys)

    def __contains__(self, key: str) -> bool:
        """Check if key is in spaces.

        Args:
            key: Space name to check

        Returns:
            True if key is in spaces, False otherwise
        """
        return key in self.spaces


# Compatibility utilities
def get_gym_version() -> str:
    """Get the name of the gym library being used.

    Returns:
        "gymnasium" if using gymnasium, "gym" if using legacy gym
    """
    return GYM_VERSION


def make_env(*args: Any, **kwargs: Any) -> Any:
    """Create an environment using the available gym library.

    This function wraps gym.make() to provide consistent behavior
    across gym and gymnasium.

    Args:
        *args: Positional arguments to pass to gym.make()
        **kwargs: Keyword arguments to pass to gym.make()

    Returns:
        Environment instance
    """
    return gym.make(*args, **kwargs)


# Version-specific compatibility fixes
if USING_GYMNASIUM:
    # Gymnasium uses different return signature for step()
    # (obs, reward, terminated, truncated, info) vs (obs, reward, done, info)

    def normalize_step_result(
        result: tuple[Any, ...]
    ) -> tuple[Any, float, bool, dict[str, Any]]:
        """Normalize step result to legacy gym format.

        Gymnasium's step() returns 5 values (obs, reward, terminated, truncated, info)
        while legacy gym returns 4 values (obs, reward, done, info).

        This function converts gymnasium format to legacy format for compatibility.

        Args:
            result: Step result tuple from environment

        Returns:
            Tuple of (observation, reward, done, info) in legacy gym format
        """
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = terminated or truncated
            return obs, reward, done, info
        else:
            # Already in legacy format
            return result  # type: ignore[return-value]

else:
    # Legacy gym - no conversion needed
    def normalize_step_result(
        result: tuple[Any, ...]
    ) -> tuple[Any, float, bool, dict[str, Any]]:
        """Pass through step result unchanged for legacy gym.

        Args:
            result: Step result tuple from environment

        Returns:
            Unchanged step result tuple
        """
        return result  # type: ignore[return-value]


# Re-export common gym/gymnasium symbols
__all__ = [
    "gym",
    "spaces",
    "Space",
    "DictType",
    "USING_GYMNASIUM",
    "GYM_VERSION",
    "get_gym_version",
    "make_env",
    "normalize_step_result",
]
