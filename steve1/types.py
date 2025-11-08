"""Type definitions for STEVE-1.

This module provides type hints and protocols for STEVE-1 components,
enabling better IDE support, type checking, and documentation.
"""

from typing import Any, Protocol, TypedDict

import numpy as np
import numpy.typing as npt
import torch
from steve1.compat import spaces


# NumPy array type aliases
ImageArray = npt.NDArray[np.uint8]  # (H, W, 3) RGB image
FloatArray = npt.NDArray[np.floating[Any]]  # Generic float array
IntArray = npt.NDArray[np.integer[Any]]  # Generic int array


# Minecraft observation types
class MinecraftObservation(TypedDict, total=False):
    """Observation from Minecraft environment.

    Attributes:
        pov: First-person RGB image observation (H, W, 3)
        inventory: Player inventory state (optional)
        equipped_items: Currently equipped items (optional)
    """

    pov: ImageArray
    inventory: dict[str, int]
    equipped_items: dict[str, Any]


# Minecraft action types
class MinecraftActionDict(TypedDict):
    """Action for Minecraft environment (dict format).

    Attributes:
        camera: Camera movement (yaw, pitch) in degrees
        buttons: Binary button states
    """

    camera: FloatArray  # shape: (2,)
    buttons: IntArray  # shape: (n_buttons,)


class TransformedMinecraftAction(TypedDict, total=False):
    """Transformed action for Minecraft (human-readable format).

    This is the action format after transformation, with separate
    keys for each action type.

    Attributes:
        camera: Camera movement (yaw, pitch)
        attack: Attack button
        forward: Forward movement
        back: Backward movement
        left: Strafe left
        right: Strafe right
        jump: Jump button
        sneak: Sneak button
        sprint: Sprint button
        use: Use/place block button
        drop: Drop item button
        inventory: Open inventory
        hotbar.1-9: Select hotbar slots 1-9
        swapHands: Swap hands
        pickItem: Pick block
        ESC: Escape key
    """

    camera: npt.NDArray[np.float32]
    attack: int
    forward: int
    back: int
    left: int
    right: int
    jump: int
    sneak: int
    sprint: int
    use: int
    drop: int
    inventory: int


# Agent input types
class AgentInput(TypedDict, total=False):
    """Input to the agent policy.

    Attributes:
        img: Preprocessed image observation
        mineclip_embed: MineCLIP goal embedding (optional)
    """

    img: torch.Tensor  # shape: (batch, H, W, 3)
    mineclip_embed: torch.Tensor  # shape: (batch, embed_dim)


# MineCLIP embedding
Embedding = npt.NDArray[np.float32]  # shape: (embed_dim,)


# Environment protocol
class MinecraftEnv(Protocol):
    """Protocol for Minecraft-like environments.

    This protocol defines the interface that STEVE-1 expects from
    Minecraft environments (MineRL, MineDojo, etc.).
    """

    @property
    def action_space(self) -> spaces.Dict:
        """Get the action space definition."""
        ...

    @property
    def observation_space(self) -> spaces.Dict:
        """Get the observation space definition."""
        ...

    @property
    def task(self) -> Any:
        """Get the task configuration."""
        ...

    def reset(self) -> MinecraftObservation:
        """Reset the environment.

        Returns:
            Initial observation
        """
        ...

    def step(
        self, action: TransformedMinecraftAction
    ) -> tuple[MinecraftObservation, float, bool, dict[str, Any]]:
        """Take a step in the environment.

        Args:
            action: Action to execute

        Returns:
            Tuple of (observation, reward, done, info)
        """
        ...

    def close(self) -> None:
        """Close the environment and cleanup resources."""
        ...


# Policy protocol
class MinecraftPolicy(Protocol):
    """Protocol for Minecraft agent policies.

    This protocol defines the interface for VPT-like policies
    that generate actions from observations.
    """

    def initial_state(self, batch_size: int) -> Any:
        """Get initial hidden state for the policy.

        Args:
            batch_size: Batch size for hidden state

        Returns:
            Initial hidden state (format depends on policy architecture)
        """
        ...

    def act(
        self,
        agent_input: AgentInput,
        first: torch.Tensor,
        state: Any,
        *,
        stochastic: bool = True,
        cond_scale: float | None = None,
    ) -> tuple[MinecraftActionDict, Any, dict[str, Any]]:
        """Generate action from observation.

        Args:
            agent_input: Preprocessed observation
            first: Episode start flags (batch,)
            state: Current hidden state
            stochastic: Whether to sample stochastically
            cond_scale: Classifier-free guidance scale (optional)

        Returns:
            Tuple of (action, next_state, info)
        """
        ...

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], *, strict: bool = True) -> Any:
        """Load model weights.

        Args:
            state_dict: Model state dictionary
            strict: Whether to strictly enforce key matching

        Returns:
            Missing and unexpected keys
        """
        ...

    def to(self, device: torch.device | str) -> "MinecraftPolicy":
        """Move policy to device.

        Args:
            device: Target device

        Returns:
            Self for chaining
        """
        ...


# Training types
class TrainingConfig(TypedDict, total=False):
    """Configuration for training STEVE-1.

    Attributes:
        learning_rate: Learning rate for optimizer
        batch_size: Batch size for training
        n_frames: Total number of frames to train on
        warmup_frames: Number of warmup frames
        weight_decay: Weight decay for optimizer
        gradient_clip: Gradient clipping threshold
        checkpoint_dir: Directory to save checkpoints
        wandb_project: Weights & Biases project name
    """

    learning_rate: float
    batch_size: int
    n_frames: int
    warmup_frames: int
    weight_decay: float
    gradient_clip: float
    checkpoint_dir: str
    wandb_project: str


# Episode storage types
class EpisodeMetadata(TypedDict, total=False):
    """Metadata for an episode.

    Attributes:
        episode_id: Unique episode identifier
        length: Number of timesteps in episode
        reward: Total reward for episode
        success: Whether episode was successful
    """

    episode_id: str
    length: int
    reward: float
    success: bool


__all__ = [
    # Array types
    "ImageArray",
    "FloatArray",
    "IntArray",
    "Embedding",
    # Observation and action types
    "MinecraftObservation",
    "MinecraftActionDict",
    "TransformedMinecraftAction",
    "AgentInput",
    # Protocols
    "MinecraftEnv",
    "MinecraftPolicy",
    # Configuration types
    "TrainingConfig",
    "EpisodeMetadata",
]
