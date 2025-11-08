"""
STEVE-1 Offline Model Integration Example

Demonstrates how to use STEVE-1 with offline local models instead of external APIs.
"""

import cv2
import torch
import numpy as np
from typing import Dict
import argparse

from steve1.config import PRIOR_INFO, DEVICE
from steve1.data.text_alignment.vae import load_vae_model
from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env, load_mineclip_wconfig
from steve1.utils.embed_utils import get_prior_embed

# Import offline models
from steve1.offline_models import (
    create_steve1_offline_agent,
    STEVE1OfflineAdapter,
    TaskType
)
from steve1.offline_models.steve1_adapter import GameContext


def extract_game_context(obs: Dict) -> GameContext:
    """
    Extract game context from observation

    Args:
        obs: MineRL observation

    Returns:
        GameContext object
    """
    return GameContext(
        inventory=obs.get("inventory", {}),
        health=obs.get("life_stat", {}).get("life", 20.0),
        hunger=obs.get("life_stat", {}).get("food", 20.0),
        position=(0.0, 0.0, 0.0),  # Not available in basic obs
        nearby_entities=[],  # Not available in basic obs
        time_of_day="day",  # Default
        biome="plains"  # Default
    )


def run_offline_steve1(
    goal_text: str,
    gameplay_length: int = 1000,
    save_video_path: str = "output.mp4",
    in_model: str = "data/weights/vpt/2x.model",
    in_weights: str = "data/weights/steve1/steve1.weights",
    cond_scale: float = 6.0,
    enable_strategic: bool = True,
    strategic_interval: int = 100,
    primary_model: str = "nemotron"
):
    """
    Run STEVE-1 with offline models

    Args:
        goal_text: Text description of goal
        gameplay_length: Number of steps to run
        save_video_path: Path to save output video
        in_model: Path to VPT model
        in_weights: Path to STEVE-1 weights
        cond_scale: Conditioning scale for agent
        enable_strategic: Enable strategic planning layer
        strategic_interval: Steps between strategic planning
        primary_model: Primary model to use (nemotron/hermes/celeste)
    """
    print(f"\n{'='*60}")
    print(f"STEVE-1 Offline Model Integration")
    print(f"{'='*60}")
    print(f"Goal: {goal_text}")
    print(f"Primary Model: {primary_model}")
    print(f"Strategic Planning: {'Enabled' if enable_strategic else 'Disabled'}")
    print(f"{'='*60}\n")

    # 1. Load STEVE-1 components
    print("Loading STEVE-1 components...")
    agent, mineclip, env = load_mineclip_agent_env(
        in_model,
        in_weights,
        seed=None,
        cond_scale=cond_scale
    )

    # Load prior for text-to-embedding
    prior = load_vae_model(PRIOR_INFO)

    # Get goal embedding
    print(f"Encoding goal: {goal_text}")
    goal_embed = get_prior_embed(goal_text, mineclip, prior, DEVICE)

    # 2. Create offline model adapter
    print(f"\nInitializing offline model adapter...")
    offline_adapter = create_steve1_offline_agent(
        enable_strategic=enable_strategic,
        strategic_interval=strategic_interval,
        primary_model=primary_model,
        enable_caching=True
    )

    # 3. Run agent with offline decision making
    print(f"\nRunning agent for {gameplay_length} steps...")
    obs = env.reset()
    gameplay_frames = []

    for step in range(gameplay_length):
        # Extract game context
        context = extract_game_context(obs)

        # Use offline model for high-level decision making
        # This provides strategic guidance beyond the base VPT behavior
        action_desc, metadata = offline_adapter.decide_action(
            observation=obs,
            goal_text=goal_text,
            context=context
        )

        # Get VPT action conditioned on goal embedding
        with torch.cuda.amp.autocast():
            minerl_action = agent.get_action(obs, goal_embed)

        # Execute action
        obs, reward, done, info = env.step(minerl_action)

        # Record frame
        frame = obs['pov']
        frame = cv2.resize(frame, (128, 128))
        gameplay_frames.append(frame)

        # Log progress
        if (step + 1) % 100 == 0:
            print(f"Step {step + 1}/{gameplay_length} - "
                  f"Action: {action_desc} - "
                  f"Plan: {metadata['plan_progress']}")

        if done:
            print(f"Episode finished at step {step + 1}")
            break

    # 4. Save video
    print(f"\nSaving video to {save_video_path}...")
    save_video(gameplay_frames, save_video_path)

    # 5. Print metrics
    print(f"\n{'='*60}")
    print("Performance Metrics")
    print(f"{'='*60}")

    metrics = offline_adapter.get_metrics()

    print(f"\nAdapter Stats:")
    print(f"  Total Steps: {metrics['adapter']['total_steps']}")
    print(f"  Plan Steps: {metrics['adapter']['plan_steps']}")
    print(f"  Plan Progress: {metrics['adapter']['plan_progress']}")

    print(f"\nRouter Stats:")
    router_metrics = metrics['router']
    print(f"  Total Requests: {router_metrics['total_requests']}")
    print(f"  Cache Hits: {router_metrics['cache_hits']}")
    if router_metrics['total_requests'] > 0:
        cache_rate = router_metrics['cache_hit_rate'] * 100
        print(f"  Cache Hit Rate: {cache_rate:.1f}%")

    if router_metrics['average_latency']:
        print(f"\n  Average Latencies:")
        for model, latency in router_metrics['average_latency'].items():
            print(f"    {model}: {latency:.3f}s")

    print(f"{'='*60}\n")

    env.close()


def save_video(frames, filepath: str, fps: int = 30):
    """Save frames as video"""
    if not frames:
        return

    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filepath, fourcc, fps, (width, height))

    for frame in frames:
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()
    print(f"Video saved successfully!")


def demo_model_comparison():
    """
    Demo: Compare different models for different goal types
    """
    goals = [
        ("chop tree", "action_planning", "nemotron"),
        ("build house", "strategic", "hermes"),
        ("avoid creeper", "reactive", "celeste"),
    ]

    print("\n" + "="*60)
    print("Model Comparison Demo")
    print("="*60 + "\n")

    for goal_text, task_type, recommended_model in goals:
        print(f"\nGoal: {goal_text}")
        print(f"Task Type: {task_type}")
        print(f"Recommended Model: {recommended_model}")

        # Run with recommended model
        run_offline_steve1(
            goal_text=goal_text,
            gameplay_length=100,  # Short demo
            save_video_path=f"demo_{task_type}.mp4",
            enable_strategic=True,
            primary_model=recommended_model
        )


def demo_adaptive_routing():
    """
    Demo: Adaptive model routing based on game state
    """
    print("\n" + "="*60)
    print("Adaptive Routing Demo")
    print("="*60 + "\n")

    goal = "gather wood and build crafting table"

    # Create adapter with all models available
    adapter = create_steve1_offline_agent(
        enable_strategic=True,
        strategic_interval=50,
        primary_model="nemotron"
    )

    print("Adapter will automatically route between models:")
    print("  - Nemotron: Action planning (gather, build)")
    print("  - Hermes: Strategic planning (goal breakdown)")
    print("  - Celeste: Emergency reactions (danger)")

    # This would normally run in the game loop
    # Here we just demonstrate the routing logic

    # Strategic planning (Hermes)
    print("\n[Strategic Layer - Hermes]")
    action, meta = adapter.decide_action(
        observation={},
        goal_text=goal,
        force_strategic=True
    )
    print(f"Plan: {adapter.current_plan}")

    # Tactical planning (Nemotron)
    print("\n[Tactical Layer - Nemotron]")
    action, meta = adapter.decide_action(
        observation={},
        goal_text=goal
    )
    print(f"Next Action: {action}")

    # Emergency reaction (Celeste)
    print("\n[Reactive Layer - Celeste]")
    emergency_context = GameContext(
        inventory={},
        health=3.0,  # Low health!
        hunger=10.0,
        position=(0, 0, 0),
        nearby_entities=["zombie", "skeleton"],
        time_of_day="night",
        biome="plains"
    )

    action, meta = adapter.decide_action(
        observation={},
        goal_text=goal,
        context=emergency_context
    )
    print(f"Emergency Action: {action}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run STEVE-1 with offline local models"
    )
    parser.add_argument(
        "--goal",
        type=str,
        default="chop tree",
        help="Goal text description"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Number of gameplay steps"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="offline_steve1_output.mp4",
        help="Output video path"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nemotron",
        choices=["nemotron", "hermes", "celeste"],
        help="Primary model to use"
    )
    parser.add_argument(
        "--strategic",
        action="store_true",
        default=True,
        help="Enable strategic planning"
    )
    parser.add_argument(
        "--demo",
        type=str,
        choices=["comparison", "adaptive"],
        help="Run demo mode"
    )

    args = parser.parse_args()

    if args.demo == "comparison":
        demo_model_comparison()
    elif args.demo == "adaptive":
        demo_adaptive_routing()
    else:
        run_offline_steve1(
            goal_text=args.goal,
            gameplay_length=args.steps,
            save_video_path=args.output,
            enable_strategic=args.strategic,
            primary_model=args.model
        )
