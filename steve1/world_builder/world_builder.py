"""
Main World Builder Interface

High-level API for executing complex building tasks with STEVE-1.
"""

import logging
import os
from typing import Dict, List, Optional
from dataclasses import dataclass
import torch
import cv2
from tqdm import tqdm

from steve1.config import PRIOR_INFO, DEVICE
from steve1.data.text_alignment.vae import load_vae_model
from steve1.utils.embed_utils import get_prior_embed
from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env
from steve1.utils.video_utils import save_frames_as_video
from steve1.world_builder.hierarchical_controller import HierarchicalController
from steve1.offline_models.model_router import OfflineModelRouter

logger = logging.getLogger(__name__)

FPS = 30


@dataclass
class BuildResult:
    """Result of a building task execution"""
    success: bool
    goal: str
    execution_time: float
    total_steps: int
    blocks_placed: int
    frames: List
    error_message: Optional[str] = None

    def save_video(self, filepath: str):
        """Save execution video"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        save_frames_as_video(self.frames, filepath, FPS, to_bgr=True)
        logger.info(f"Saved video to {filepath}")


class WorldBuilder:
    """
    High-level interface for STEVE-1 world building

    Combines hierarchical controller with STEVE-1 execution to build
    complex structures from natural language commands.
    """

    def __init__(
        self,
        vpt_model: str = 'data/weights/vpt/2x.model',
        steve1_weights: str = 'data/weights/steve1/steve1.weights',
        prior_weights: str = 'data/weights/steve1/steve1_prior.pt',
        cond_scale: float = 6.0,
        enable_strategic: bool = True,
        enable_reactive: bool = True,
        strategic_interval: int = 100
    ):
        """
        Initialize World Builder

        Args:
            vpt_model: Path to VPT model
            steve1_weights: Path to STEVE-1 weights
            prior_weights: Path to prior model weights
            cond_scale: Conditioning scale for STEVE-1
            enable_strategic: Enable strategic planning layer
            enable_reactive: Enable reactive control layer
            strategic_interval: Steps between strategic replanning
        """
        logger.info("Initializing World Builder...")

        # Store configuration
        self.vpt_model = vpt_model
        self.steve1_weights = steve1_weights
        self.prior_weights = prior_weights
        self.cond_scale = cond_scale

        # Initialize hierarchical controller
        logger.info("Initializing hierarchical controller...")
        self.controller = HierarchicalController(
            enable_strategic=enable_strategic,
            enable_reactive=enable_reactive,
            strategic_interval=strategic_interval
        )

        # Load models (lazy loaded on first execution)
        self.agent = None
        self.mineclip = None
        self.prior = None
        self.env = None

        logger.info("World Builder initialized successfully")

    def _ensure_models_loaded(self):
        """Ensure all models are loaded"""
        if self.agent is None:
            logger.info("Loading STEVE-1 models...")
            self.agent, self.mineclip, self.env = load_mineclip_agent_env(
                self.vpt_model,
                self.steve1_weights,
                seed=None,
                cond_scale=self.cond_scale
            )

            # Load prior model
            logger.info("Loading prior model...")
            self.prior = load_vae_model(PRIOR_INFO)

            logger.info("All models loaded successfully")

    def build(
        self,
        goal: str,
        max_steps: int = 1000,
        save_video: bool = True,
        video_path: Optional[str] = None
    ) -> BuildResult:
        """
        Execute building task from natural language goal

        Args:
            goal: Natural language description of what to build
            max_steps: Maximum execution steps
            save_video: Whether to save execution video
            video_path: Path to save video (auto-generated if None)

        Returns:
            BuildResult with execution details
        """
        logger.info(f"Starting build task: {goal}")

        # Ensure models loaded
        self._ensure_models_loaded()

        # Reset environment and controller
        obs = self.env.reset()
        self.controller.reset()

        # Storage for video frames
        frames = []
        blocks_placed = 0

        import time
        start_time = time.time()

        try:
            # Main execution loop
            for step in tqdm(range(max_steps), desc="Building"):
                # Get action from hierarchical controller
                action_text = self.controller.execute_goal(goal, obs)

                # Convert text to embedding
                with torch.cuda.amp.autocast():
                    text_embed = self.mineclip.encode_text(action_text).detach().cpu().numpy()

                with torch.no_grad(), torch.cuda.amp.autocast():
                    prompt_embed = self.prior(torch.tensor(text_embed).float().to(DEVICE)).cpu().detach().numpy()

                # Execute action with STEVE-1
                with torch.cuda.amp.autocast():
                    minerl_action = self.agent.get_action(obs, prompt_embed)

                # Step environment
                obs, reward, done, info = self.env.step(minerl_action)

                # Track blocks placed (if available in observation)
                if 'blocks_placed' in info:
                    blocks_placed += info['blocks_placed']

                # Store frame
                frame = obs['pov']
                frame = cv2.resize(frame, (128, 128))
                frames.append(frame)

                # Check if task complete
                progress = self.controller.get_progress_summary()
                if progress.get('is_complete', False):
                    logger.info(f"Task completed at step {step}")
                    break

                # Check for done condition
                if done:
                    logger.warning(f"Environment episode ended at step {step}")
                    break

            execution_time = time.time() - start_time

            # Create result
            result = BuildResult(
                success=True,
                goal=goal,
                execution_time=execution_time,
                total_steps=step + 1,
                blocks_placed=blocks_placed,
                frames=frames
            )

            # Save video if requested
            if save_video:
                if video_path is None:
                    video_path = f"data/world_builder_videos/{goal.replace(' ', '_')[:50]}.mp4"
                result.save_video(video_path)

            logger.info(f"Build completed: {result.total_steps} steps in {result.execution_time:.1f}s")

            return result

        except Exception as e:
            logger.error(f"Build failed: {e}")
            execution_time = time.time() - start_time

            return BuildResult(
                success=False,
                goal=goal,
                execution_time=execution_time,
                total_steps=len(frames),
                blocks_placed=blocks_placed,
                frames=frames,
                error_message=str(e)
            )

    def build_batch(
        self,
        goals: List[str],
        max_steps_per_goal: int = 500
    ) -> List[BuildResult]:
        """
        Execute multiple building tasks sequentially

        Args:
            goals: List of building goals
            max_steps_per_goal: Max steps per goal

        Returns:
            List of BuildResults
        """
        results = []

        for goal in goals:
            logger.info(f"\n{'='*60}\nExecuting: {goal}\n{'='*60}\n")
            result = self.build(goal, max_steps=max_steps_per_goal)
            results.append(result)

            # Brief pause between tasks
            import time
            time.sleep(2)

        # Summary
        successful = sum(1 for r in results if r.success)
        logger.info(f"\nBatch complete: {successful}/{len(results)} successful")

        return results

    def get_metrics(self) -> Dict:
        """Get world builder metrics"""
        return {
            "controller_metrics": self.controller.get_metrics(),
            "models_loaded": self.agent is not None,
        }

    def close(self):
        """Close environment and cleanup"""
        if self.env:
            self.env.close()
            logger.info("Environment closed")


# Convenience functions

def build(
    goal: str,
    max_steps: int = 1000,
    save_video: bool = True
) -> BuildResult:
    """
    Quick build function

    Args:
        goal: What to build
        max_steps: Maximum steps
        save_video: Save execution video

    Returns:
        BuildResult
    """
    builder = WorldBuilder()
    result = builder.build(goal, max_steps, save_video)
    builder.close()
    return result


def build_simple_structure(
    structure_type: str = "platform",
    size: int = 5,
    material: str = "dirt"
) -> BuildResult:
    """
    Build a simple structure with defaults

    Args:
        structure_type: Type of structure (platform, wall, pillar, room)
        size: Size in blocks
        material: Building material

    Returns:
        BuildResult
    """
    goals = {
        "platform": f"build a {size}x{size} platform of {material}",
        "wall": f"build a {size}-block high wall of {material}",
        "pillar": f"build a {size}-block high pillar of {material}",
        "room": f"build a {size}x{size}x{size} room with {material} walls",
    }

    goal = goals.get(structure_type, f"build a {structure_type} with {material}")
    return build(goal)


# Example usage
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Test simple building task
    logger.info("Testing World Builder with simple task...")

    result = build_simple_structure(
        structure_type="platform",
        size=3,
        material="dirt"
    )

    if result.success:
        logger.info(f"✓ Build successful!")
        logger.info(f"  Steps: {result.total_steps}")
        logger.info(f"  Time: {result.execution_time:.1f}s")
        logger.info(f"  Blocks placed: {result.blocks_placed}")
    else:
        logger.error(f"✗ Build failed: {result.error_message}")
