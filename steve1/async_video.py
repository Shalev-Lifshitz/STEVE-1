"""Asynchronous video generation for STEVE-1.

This module provides async/await support for video generation,
enabling concurrent processing of multiple prompts and better
resource utilization.

Example:
    >>> import asyncio
    >>> from steve1.async_video import generate_video_async, batch_generate_videos
    >>>
    >>> # Generate single video
    >>> video_path = asyncio.run(generate_video_async(
    ...     agent=agent,
    ...     env=env,
    ...     prompt="mine diamond",
    ...     output_path="output.mp4"
    ... ))
    >>>
    >>> # Generate multiple videos concurrently
    >>> prompts = ["mine diamond", "build house", "hunt pig"]
    >>> videos = asyncio.run(batch_generate_videos(
    ...     agent=agent,
    ...     env_factory=lambda: make_env(),
    ...     prompts=prompts,
    ...     output_dir="videos/",
    ...     max_concurrent=4
    ... ))
"""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from steve1.exceptions import VideoGenerationError
from steve1.types import MinecraftEnv, MinecraftObservation
from steve1.VPT.agent import MineRLAgent


async def generate_video_async(
    agent: MineRLAgent,
    env: MinecraftEnv,
    goal_embed: np.ndarray,
    output_path: str | Path,
    *,
    max_frames: int = 1000,
    fps: int = 20,
    codec: str = "mp4v",
) -> Path:
    """Asynchronously generate gameplay video from goal embedding.

    This function runs agent inference and video encoding in a thread pool
    to avoid blocking the event loop. It's suitable for generating multiple
    videos concurrently.

    Args:
        agent: STEVE-1 agent instance
        env: Minecraft environment
        goal_embed: MineCLIP goal embedding
        output_path: Path to save the video
        max_frames: Maximum number of frames to generate
        fps: Frames per second for output video
        codec: Video codec (default: mp4v)

    Returns:
        Path to the generated video file

    Raises:
        VideoGenerationError: If video generation fails

    Example:
        >>> agent = MineRLConditionalAgent(env, device="cuda")
        >>> agent.load_weights("weights/steve1.weights")
        >>> goal_embed = get_mineclip_embed("mine diamond")
        >>>
        >>> video_path = await generate_video_async(
        ...     agent, env, goal_embed, "diamond_mining.mp4"
        ... )
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[np.ndarray] = []
    frame_count = 0

    try:
        # Reset environment (may block - run in thread pool)
        obs = await asyncio.to_thread(env.reset)

        # Initialize video writer parameters
        frame_shape = obs["pov"].shape[:2][::-1]  # (width, height)
        fourcc = cv2.VideoWriter_fourcc(*codec)

        # Generate frames
        for step in range(max_frames):
            # Agent inference (GPU operation - run in thread pool)
            action = await asyncio.to_thread(
                agent.get_action, obs, goal_embed
            )

            # Environment step (may block - run in thread pool)
            obs, reward, done, info = await asyncio.to_thread(
                env.step, action
            )

            frames.append(obs["pov"].copy())
            frame_count += 1

            # Allow other tasks to run
            if step % 10 == 0:
                await asyncio.sleep(0)

            if done:
                break

        # Write video (I/O bound - run in thread pool)
        await asyncio.to_thread(
            _write_video_sync,
            frames,
            output_path,
            fps,
            fourcc,
            frame_shape,
        )

        return output_path

    except Exception as e:
        raise VideoGenerationError(
            output_path=output_path,
            reason=str(e),
            frame_count=frame_count,
        ) from e


def _write_video_sync(
    frames: list[np.ndarray],
    output_path: Path,
    fps: int,
    fourcc: int,
    frame_shape: tuple[int, int],
) -> None:
    """Synchronously write frames to video file.

    This function is called by generate_video_async via asyncio.to_thread.

    Args:
        frames: List of RGB frames
        output_path: Output video path
        fps: Frames per second
        fourcc: Video codec code
        frame_shape: Frame dimensions (width, height)

    Raises:
        VideoGenerationError: If writing fails
    """
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        frame_shape,
    )

    try:
        for frame in frames:
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
    finally:
        writer.release()


async def batch_generate_videos(
    agent: MineRLAgent,
    env_factory: Callable[[], MinecraftEnv],
    goal_embeds: list[np.ndarray],
    output_dir: str | Path,
    *,
    max_concurrent: int = 4,
    max_frames: int = 1000,
    fps: int = 20,
    prefix: str = "video",
) -> list[Path]:
    """Generate multiple videos concurrently.

    This function generates videos for multiple goal embeddings in parallel,
    with a limit on concurrent executions to avoid resource exhaustion.

    Args:
        agent: STEVE-1 agent instance (shared across tasks)
        env_factory: Factory function to create environment instances
        goal_embeds: List of MineCLIP goal embeddings
        output_dir: Directory to save videos
        max_concurrent: Maximum number of concurrent video generations
        max_frames: Maximum frames per video
        fps: Frames per second
        prefix: Filename prefix for videos

    Returns:
        List of paths to generated videos

    Example:
        >>> def make_env():
        ...     return gym.make("MineRL-...")
        >>>
        >>> embeds = [
        ...     get_mineclip_embed("mine diamond"),
        ...     get_mineclip_embed("build house"),
        ...     get_mineclip_embed("hunt pig"),
        ... ]
        >>>
        >>> videos = await batch_generate_videos(
        ...     agent=agent,
        ...     env_factory=make_env,
        ...     goal_embeds=embeds,
        ...     output_dir="videos/",
        ...     max_concurrent=4
        ... )
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Semaphore to limit concurrent executions
    semaphore = asyncio.Semaphore(max_concurrent)

    async def generate_with_limit(
        idx: int,
        goal_embed: np.ndarray,
    ) -> Path:
        """Generate video with concurrency limit."""
        async with semaphore:
            # Create environment for this task
            env = await asyncio.to_thread(env_factory)

            try:
                output_path = output_dir / f"{prefix}_{idx:03d}.mp4"
                return await generate_video_async(
                    agent=agent,
                    env=env,
                    goal_embed=goal_embed,
                    output_path=output_path,
                    max_frames=max_frames,
                    fps=fps,
                )
            finally:
                # Cleanup environment
                if hasattr(env, "close"):
                    await asyncio.to_thread(env.close)

    # Create tasks for all videos
    tasks = [
        generate_with_limit(idx, embed)
        for idx, embed in enumerate(goal_embeds)
    ]

    # Wait for all videos to complete
    return await asyncio.gather(*tasks)


async def generate_video_with_text_async(
    agent: MineRLAgent,
    env: MinecraftEnv,
    mineclip_model: Any,
    text_prompt: str,
    output_path: str | Path,
    *,
    max_frames: int = 1000,
    fps: int = 20,
) -> Path:
    """Generate video from text prompt asynchronously.

    This is a convenience function that combines text embedding generation
    with video generation.

    Args:
        agent: STEVE-1 agent instance
        env: Minecraft environment
        mineclip_model: MineCLIP model for text embedding
        text_prompt: Text prompt describing desired behavior
        output_path: Path to save the video
        max_frames: Maximum number of frames
        fps: Frames per second

    Returns:
        Path to the generated video

    Example:
        >>> video_path = await generate_video_with_text_async(
        ...     agent=agent,
        ...     env=env,
        ...     mineclip_model=mineclip,
        ...     text_prompt="mine diamond",
        ...     output_path="diamond_mining.mp4"
        ... )
    """
    # Generate embedding in thread pool (may use GPU)
    goal_embed = await asyncio.to_thread(
        mineclip_model.encode_text,
        [text_prompt],
    )

    # Extract first embedding if batch
    if len(goal_embed.shape) > 1:
        goal_embed = goal_embed[0]

    return await generate_video_async(
        agent=agent,
        env=env,
        goal_embed=goal_embed,
        output_path=output_path,
        max_frames=max_frames,
        fps=fps,
    )


__all__ = [
    "generate_video_async",
    "batch_generate_videos",
    "generate_video_with_text_async",
]
