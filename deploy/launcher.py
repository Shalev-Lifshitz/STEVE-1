#!/usr/bin/env python3
"""
STEVE-1 Production Agent Launcher

Manages single and multi-agent deployments with health monitoring,
auto-restart, and graceful shutdown.
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List

import torch
import yaml

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from steve1.config import DEVICE
from steve1.data.text_alignment.vae import load_vae_model
from steve1.utils.embed_utils import get_prior_embed
from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig
from steve1.config import PRIOR_INFO


@dataclass
class AgentStatus:
    """Track agent execution status"""
    agent_id: str
    prompt: str
    status: str  # initializing, running, completed, failed
    start_time: float
    end_time: Optional[float] = None
    steps_completed: int = 0
    video_path: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class ProductionLauncher:
    """Manages STEVE-1 agent lifecycle in production"""

    def __init__(self, config_path: str = "deploy/config/production.yaml"):
        self.config = self._load_config(config_path)
        self._setup_logging()
        self._setup_environment()
        self._setup_signal_handlers()

        self.agents: Dict[str, AgentStatus] = {}
        self.shutdown_requested = False

        self.logger.info("Production launcher initialized")
        self.logger.info(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        self.logger.info(f"Max concurrent agents: {self.config['resources']['max_agents_concurrent']}")

    def _load_config(self, config_path: str) -> dict:
        """Load production configuration"""
        with open(config_path) as f:
            return yaml.safe_load(f)

    def _setup_logging(self):
        """Configure production logging"""
        log_config = self.config['logging']

        # Create logs directory
        os.makedirs('logs', exist_ok=True)

        # Configure logging
        handlers = []

        if log_config['console']:
            handlers.append(logging.StreamHandler(sys.stdout))

        if log_config['file']:
            handlers.append(logging.FileHandler(log_config['file']))

        logging.basicConfig(
            level=getattr(logging, log_config['level']),
            format=log_config['format'],
            handlers=handlers
        )

        self.logger = logging.getLogger('steve1.launcher')

    def _setup_environment(self):
        """Configure environment variables"""
        env_config = self.config['environment']

        # Set Java home for Minecraft
        if env_config['java_home']:
            os.environ['JAVA_HOME'] = env_config['java_home']
            java_bin = os.path.join(env_config['java_home'], 'bin')
            os.environ['PATH'] = f"{java_bin}:{os.environ['PATH']}"

        # Set GPU
        if env_config['cuda_visible_devices']:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(env_config['cuda_visible_devices'])

        # Headless display
        if env_config['display'] is None:
            os.environ.pop('DISPLAY', None)

        self.logger.info("Environment configured for headless operation")

    def _setup_signal_handlers(self):
        """Handle graceful shutdown signals"""
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        self.logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.shutdown_requested = True

    def launch_single_agent(self, prompt: str, agent_id: Optional[str] = None) -> AgentStatus:
        """
        Launch a single STEVE-1 agent

        Args:
            prompt: Text prompt for the agent
            agent_id: Unique identifier (auto-generated if not provided)

        Returns:
            AgentStatus object tracking execution
        """
        if agent_id is None:
            agent_id = f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.logger.info(f"Launching agent {agent_id} with prompt: '{prompt}'")

        # Create status tracker
        status = AgentStatus(
            agent_id=agent_id,
            prompt=prompt,
            status="initializing",
            start_time=time.time()
        )
        self.agents[agent_id] = status

        try:
            # Load models
            status.status = "loading_models"
            self._save_status()

            self.logger.info("Loading MineCLIP...")
            mineclip = load_mineclip_wconfig()

            self.logger.info("Loading prior...")
            prior = load_vae_model(PRIOR_INFO)

            # Generate prompt embedding
            self.logger.info("Encoding text prompt...")
            prompt_embed = get_prior_embed(prompt, mineclip, prior, DEVICE)

            # Run agent
            status.status = "running"
            self._save_status()

            video_path = self._run_agent_inference(
                prompt=prompt,
                prompt_embed=prompt_embed,
                agent_id=agent_id
            )

            # Mark completed
            status.status = "completed"
            status.end_time = time.time()
            status.video_path = video_path

            duration = status.end_time - status.start_time
            self.logger.info(f"Agent {agent_id} completed in {duration:.1f}s")
            self.logger.info(f"Video saved to: {video_path}")

        except Exception as e:
            status.status = "failed"
            status.end_time = time.time()
            status.error = str(e)
            self.logger.error(f"Agent {agent_id} failed: {e}", exc_info=True)

        finally:
            self._save_status()

        return status

    def _run_agent_inference(self, prompt: str, prompt_embed, agent_id: str) -> str:
        """
        Run agent inference with monitoring

        Args:
            prompt: Text prompt
            prompt_embed: Encoded prompt embedding
            agent_id: Agent identifier

        Returns:
            Path to saved video
        """
        from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env
        from steve1.utils.video_utils import save_frames_as_video
        import cv2

        agent_config = self.config['agent']
        recording_config = self.config['recording']

        # Load agent and environment
        self.logger.info("Loading agent and environment...")
        agent, mineclip, env = load_mineclip_agent_env(
            in_model=self.config['models']['vpt_model'],
            in_weights=self.config['models']['steve1_weights'],
            seed=agent_config['seed'],
            cond_scale=agent_config['text_cond_scale']
        )

        # Reset environment
        self.logger.info("Resetting environment...")
        obs = env.reset()

        # Setup recording
        frames = []
        steps = 0
        max_steps = agent_config['gameplay_length']

        # Run agent loop
        self.logger.info(f"Running agent for {max_steps} steps...")

        try:
            for step in range(max_steps):
                if self.shutdown_requested:
                    self.logger.warning("Shutdown requested, stopping agent...")
                    break

                # Get action from agent
                with torch.cuda.amp.autocast():
                    action = agent.get_action(obs, prompt_embed)

                # Execute in environment
                obs, reward, done, info = env.step(action)

                # Record frame
                if recording_config['enabled']:
                    frame = obs['pov']
                    frame = cv2.resize(frame, tuple(recording_config['resolution']))
                    frames.append(frame)

                steps += 1

                # Update status
                self.agents[agent_id].steps_completed = steps

                if done:
                    self.logger.info(f"Episode finished at step {steps}")
                    break

        finally:
            env.close()

        # Save video
        if recording_config['enabled'] and frames:
            os.makedirs(recording_config['output_dir'], exist_ok=True)
            video_path = os.path.join(
                recording_config['output_dir'],
                f"{agent_id}_{prompt.replace(' ', '_')[:30]}.mp4"
            )

            self.logger.info(f"Saving {len(frames)} frames to video...")
            save_frames_as_video(
                frames,
                video_path,
                recording_config['fps'],
                to_bgr=True
            )

            return video_path

        return None

    def _save_status(self):
        """Save current agent status to disk"""
        status_file = "logs/agent_status.json"
        os.makedirs('logs', exist_ok=True)

        with open(status_file, 'w') as f:
            json.dump(
                {k: v.to_dict() for k, v in self.agents.items()},
                f,
                indent=2
            )

    def launch_batch(self, prompts: List[str], sequential: bool = True):
        """
        Launch multiple agents in batch mode

        Args:
            prompts: List of text prompts
            sequential: If True, run one at a time; if False, run concurrently
        """
        self.logger.info(f"Launching batch of {len(prompts)} agents (sequential={sequential})")

        if sequential:
            for i, prompt in enumerate(prompts):
                if self.shutdown_requested:
                    break

                self.logger.info(f"Running agent {i+1}/{len(prompts)}")
                self.launch_single_agent(prompt, agent_id=f"batch_{i+1}")

        else:
            # Concurrent execution (simplified - use multiprocessing for true parallelism)
            self.logger.warning("Concurrent mode not yet implemented, falling back to sequential")
            self.launch_batch(prompts, sequential=True)

    def print_summary(self):
        """Print execution summary"""
        print("\n" + "="*60)
        print("STEVE-1 Agent Execution Summary")
        print("="*60)

        for agent_id, status in self.agents.items():
            print(f"\nAgent: {agent_id}")
            print(f"  Prompt: {status.prompt}")
            print(f"  Status: {status.status}")
            print(f"  Steps: {status.steps_completed}")

            if status.end_time:
                duration = status.end_time - status.start_time
                print(f"  Duration: {duration:.1f}s")

            if status.video_path:
                print(f"  Video: {status.video_path}")

            if status.error:
                print(f"  Error: {status.error}")

        print("\n" + "="*60)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="STEVE-1 Production Agent Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single agent
  ./launcher.py --prompt "build a house"

  # Batch mode
  ./launcher.py --batch prompts.txt

  # Custom configuration
  ./launcher.py --config custom.yaml --prompt "mine diamonds"
        """
    )

    parser.add_argument(
        '--prompt',
        type=str,
        help='Text prompt for single agent'
    )

    parser.add_argument(
        '--batch',
        type=str,
        help='File containing prompts (one per line)'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='deploy/config/production.yaml',
        help='Configuration file'
    )

    parser.add_argument(
        '--agent-id',
        type=str,
        help='Custom agent ID'
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.prompt and not args.batch:
        parser.error("Must specify either --prompt or --batch")

    # Initialize launcher
    launcher = ProductionLauncher(config_path=args.config)

    try:
        if args.prompt:
            # Single agent mode
            launcher.launch_single_agent(args.prompt, agent_id=args.agent_id)

        elif args.batch:
            # Batch mode
            with open(args.batch) as f:
                prompts = [line.strip() for line in f if line.strip()]
            launcher.launch_batch(prompts)

    finally:
        launcher.print_summary()

    return 0


if __name__ == '__main__':
    sys.exit(main())
