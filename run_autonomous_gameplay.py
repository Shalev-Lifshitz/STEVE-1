#!/usr/bin/env python3
"""
Autonomous Gameplay Execution Script for STEVE-1

Run full autonomous Minecraft gameplay with mega sanctuary building.

Usage:
    python run_autonomous_gameplay.py --mode full
    python run_autonomous_gameplay.py --mode sanctuary-only
    python run_autonomous_gameplay.py --mode progression-only
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

from steve1.config import PRIOR_INFO, DEVICE
from steve1.data.text_alignment.vae import load_vae_model
from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env
from steve1.world_builder.autonomous_gameplay import (
    AutonomousGameplayOrchestrator,
    GamePhase,
)
from steve1.world_builder.mega_sanctuary import MegaSanctuaryArchitect
from steve1.world_builder.extended_prompts import ExtendedPromptLibrary
from steve1.world_builder.world_builder import WorldBuilder, BuildResult

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AutonomousGameplayRunner:
    """
    Runs full autonomous Minecraft gameplay with STEVE-1

    Orchestrates survival progression and mega sanctuary construction.
    """

    def __init__(
        self,
        vpt_model: str = 'data/weights/vpt/2x.model',
        steve1_weights: str = 'data/weights/steve1/steve1.weights',
        cond_scale: float = 6.0,
        max_steps_per_task: int = 500,
        save_videos: bool = True
    ):
        """
        Initialize autonomous gameplay runner

        Args:
            vpt_model: Path to VPT model
            steve1_weights: Path to STEVE-1 weights
            cond_scale: Conditioning scale
            max_steps_per_task: Maximum steps per individual task
            save_videos: Whether to save execution videos
        """
        self.vpt_model = vpt_model
        self.steve1_weights = steve1_weights
        self.cond_scale = cond_scale
        self.max_steps_per_task = max_steps_per_task
        self.save_videos = save_videos

        # Initialize components
        self.orchestrator = AutonomousGameplayOrchestrator()
        self.prompt_library = ExtendedPromptLibrary()

        # Models (lazy loaded)
        self.agent = None
        self.mineclip = None
        self.prior = None
        self.env = None

        logger.info("Autonomous Gameplay Runner initialized")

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

            logger.info("Loading prior model...")
            self.prior = load_vae_model(PRIOR_INFO)

            logger.info("All models loaded successfully")

    def run_full_autonomous_gameplay(self, max_total_steps: int = 20000) -> dict:
        """
        Run complete autonomous gameplay from spawn to mega sanctuary

        Args:
            max_total_steps: Maximum total steps across all tasks

        Returns:
            Summary of gameplay session
        """
        logger.info("\n" + "="*60)
        logger.info("STARTING FULL AUTONOMOUS GAMEPLAY")
        logger.info("="*60 + "\n")

        self._ensure_models_loaded()

        # Track overall progress
        total_steps = 0
        completed_tasks = []
        failed_tasks = []

        start_time = time.time()

        try:
            while total_steps < max_total_steps:
                # Get next task from orchestrator
                task = self.orchestrator.get_next_task()

                if task is None:
                    logger.info("🎉 ALL GAMEPLAY PHASES COMPLETE!")
                    break

                logger.info(f"\n{'='*60}")
                logger.info(f"TASK: {task.name}")
                logger.info(f"Phase: {self.orchestrator.game_state.current_phase.value}")
                logger.info(f"{'='*60}")
                logger.info(f"Description: {task.description}")
                logger.info(f"Prompts: {len(task.prompts)}")
                logger.info(f"Estimated Steps: {task.estimated_steps}")

                # Execute task
                task_result = self._execute_task(task)

                if task_result['success']:
                    completed_tasks.append(task.name)
                    self.orchestrator.complete_current_task()
                    logger.info(f"✓ Task completed: {task.name}")
                else:
                    failed_tasks.append(task.name)
                    logger.warning(f"✗ Task failed: {task.name}")

                total_steps += task_result['steps']

                # Update orchestrator with game state
                if task_result.get('final_obs'):
                    self.orchestrator.update_state_from_observation(
                        task_result['final_obs']
                    )

                # Print progress
                status = self.orchestrator.get_status_summary()
                logger.info(f"\nProgress Summary:")
                logger.info(f"  Total Steps: {total_steps}")
                logger.info(f"  Completed Tasks: {len(completed_tasks)}")
                logger.info(f"  Phase: {status['phase']}")
                logger.info(f"  Sanctuary Progress: {status['sanctuary_progress']}\n")

        except KeyboardInterrupt:
            logger.warning("\n⚠️  Gameplay interrupted by user")

        except Exception as e:
            logger.error(f"\n❌ Error during gameplay: {e}")
            import traceback
            traceback.print_exc()

        finally:
            duration = time.time() - start_time

            # Final summary
            logger.info("\n" + "="*60)
            logger.info("AUTONOMOUS GAMEPLAY SUMMARY")
            logger.info("="*60)
            logger.info(f"Duration: {duration/60:.1f} minutes")
            logger.info(f"Total Steps: {total_steps}")
            logger.info(f"Completed Tasks: {len(completed_tasks)}")
            logger.info(f"Failed Tasks: {len(failed_tasks)}")
            logger.info(f"Final Phase: {self.orchestrator.game_state.current_phase.value}")
            logger.info(f"Sanctuary Progress: {self.orchestrator.game_state.sanctuary_progress*100:.0f}%")

            return {
                'duration': duration,
                'total_steps': total_steps,
                'completed_tasks': completed_tasks,
                'failed_tasks': failed_tasks,
                'final_state': self.orchestrator.get_status_summary()
            }

    def _execute_task(self, task) -> dict:
        """Execute a single autonomous task"""
        obs = self.env.reset() if self.env._elapsed_steps == 0 else self.env.reset()

        total_steps = 0
        frames = []

        try:
            # Execute each prompt in the task
            for prompt_idx, prompt in enumerate(task.prompts):
                logger.info(f"  Executing prompt {prompt_idx+1}/{len(task.prompts)}: {prompt}")

                # Convert text to embedding
                with torch.no_grad(), torch.cuda.amp.autocast():
                    text_embed = self.mineclip.encode_text(prompt).detach().cpu().numpy()
                    prompt_embed = self.prior(
                        torch.tensor(text_embed).float().to(DEVICE)
                    ).cpu().detach().numpy()

                # Execute for steps_per_prompt
                steps_per_prompt = min(
                    task.estimated_steps // len(task.prompts),
                    self.max_steps_per_task // len(task.prompts)
                )

                for step in range(steps_per_prompt):
                    # Get action from agent
                    with torch.cuda.amp.autocast():
                        minerl_action = self.agent.get_action(obs, prompt_embed)

                    # Step environment
                    obs, reward, done, info = self.env.step(minerl_action)
                    total_steps += 1

                    # Save frame
                    if self.save_videos:
                        frames.append(obs['pov'])

                    if done:
                        logger.info("Environment episode ended")
                        obs = self.env.reset()

                    # Check if exceeded max steps
                    if total_steps >= self.max_steps_per_task:
                        logger.info(f"Reached max steps ({self.max_steps_per_task})")
                        break

                if total_steps >= self.max_steps_per_task:
                    break

            # Save video if requested
            if self.save_videos and frames:
                self._save_task_video(task, frames)

            return {
                'success': True,
                'steps': total_steps,
                'frames': frames,
                'final_obs': obs
            }

        except Exception as e:
            logger.error(f"Task execution failed: {e}")
            return {
                'success': False,
                'steps': total_steps,
                'frames': frames,
                'error': str(e)
            }

    def _save_task_video(self, task, frames):
        """Save video of task execution"""
        try:
            import cv2
            from steve1.utils.video_utils import save_frames_as_video

            video_dir = Path("data/autonomous_gameplay_videos")
            video_dir.mkdir(parents=True, exist_ok=True)

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{task.name.replace(' ', '_')}_{timestamp}.mp4"
            filepath = video_dir / filename

            save_frames_as_video(frames, str(filepath), fps=30, to_bgr=True)
            logger.info(f"  Video saved: {filepath}")

        except Exception as e:
            logger.warning(f"Failed to save video: {e}")

    def run_sanctuary_only(self, size: str = "medium") -> dict:
        """
        Run only mega sanctuary building (assumes resources available)

        Args:
            size: Sanctuary size ("small", "medium", "large", "massive")
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"BUILDING MEGA SANCTUARY ({size.upper()})")
        logger.info(f"{'='*60}\n")

        # Initialize sanctuary architect
        size_configs = {
            "small": {"width": 20, "length": 20, "wall_height": 10, "tower_height": 15},
            "medium": {"width": 30, "length": 30, "wall_height": 12, "tower_height": 20},
            "large": {"width": 40, "length": 40, "wall_height": 15, "tower_height": 25},
            "massive": {"width": 50, "length": 50, "wall_height": 18, "tower_height": 30},
        }

        config = size_configs.get(size, size_configs["medium"])
        architect = MegaSanctuaryArchitect(**config)

        # Get build phases
        phases = architect.generate_full_build_sequence()

        # Print build plan
        estimates = architect.get_total_estimates()
        materials = architect.get_material_requirements()

        logger.info("Build Plan:")
        logger.info(f"  Total Phases: {estimates['total_phases']}")
        logger.info(f"  Total Blocks: {estimates['total_blocks']}")
        logger.info(f"  Total Steps: {estimates['total_steps']}")
        logger.info(f"  Estimated Time: {estimates['estimated_time_minutes']:.1f} minutes\n")

        logger.info("Material Requirements:")
        for material, count in materials.items():
            logger.info(f"  {material}: {count}")

        # Use WorldBuilder to execute
        builder = WorldBuilder(
            vpt_model=self.vpt_model,
            steve1_weights=self.steve1_weights,
            cond_scale=self.cond_scale,
            enable_strategic=True,
            enable_reactive=True
        )

        completed_phases = []
        start_time = time.time()

        try:
            for phase in phases:
                logger.info(f"\n{'='*60}")
                logger.info(f"BUILDING: {phase.name}")
                logger.info(f"{'='*60}")

                # Execute phase as batch of prompts
                for prompt in phase.prompts:
                    result = builder.build(
                        goal=prompt,
                        max_steps=phase.estimated_steps // len(phase.prompts),
                        save_video=self.save_videos
                    )

                    if not result.success:
                        logger.warning(f"Prompt failed: {prompt}")

                completed_phases.append(phase.name)
                logger.info(f"✓ Phase complete: {phase.name}")

        except Exception as e:
            logger.error(f"Sanctuary building failed: {e}")

        finally:
            duration = time.time() - start_time
            builder.close()

            logger.info(f"\n{'='*60}")
            logger.info("SANCTUARY BUILD SUMMARY")
            logger.info(f"{'='*60}")
            logger.info(f"Duration: {duration/60:.1f} minutes")
            logger.info(f"Completed Phases: {len(completed_phases)}/{len(phases)}")

            if len(completed_phases) == len(phases):
                logger.info("\n🏰 MEGA SANCTUARY COMPLETE! 🏰\n")

        return {
            'duration': duration,
            'completed_phases': completed_phases,
            'total_phases': len(phases)
        }

    def close(self):
        """Cleanup resources"""
        if self.env:
            self.env.close()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Run autonomous STEVE-1 gameplay"
    )

    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'sanctuary-only', 'progression-only'],
        help='Gameplay mode to run'
    )

    parser.add_argument(
        '--sanctuary-size',
        type=str,
        default='medium',
        choices=['small', 'medium', 'large', 'massive'],
        help='Size of mega sanctuary'
    )

    parser.add_argument(
        '--max-steps',
        type=int,
        default=20000,
        help='Maximum total steps'
    )

    parser.add_argument(
        '--no-videos',
        action='store_true',
        help='Disable video saving'
    )

    args = parser.parse_args()

    # Create runner
    runner = AutonomousGameplayRunner(
        save_videos=not args.no_videos
    )

    try:
        if args.mode == 'full':
            logger.info("Running FULL autonomous gameplay...")
            result = runner.run_full_autonomous_gameplay(max_total_steps=args.max_steps)

        elif args.mode == 'sanctuary-only':
            logger.info("Running SANCTUARY-ONLY mode...")
            result = runner.run_sanctuary_only(size=args.sanctuary_size)

        elif args.mode == 'progression-only':
            logger.info("Running PROGRESSION-ONLY mode...")
            # TODO: Implement progression-only mode
            logger.warning("Progression-only mode not yet implemented")
            return

        logger.info("\n✅ Autonomous gameplay completed successfully!")

    except Exception as e:
        logger.error(f"\n❌ Autonomous gameplay failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    finally:
        runner.close()


if __name__ == "__main__":
    main()
