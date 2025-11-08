#!/usr/bin/env python
"""
STEVE-1 Walk Forward Demo with MineStudio

This script demonstrates STEVE-1 agent walking forward in Minecraft using MineStudio.
This is the main goal - getting the agent working with fast environment initialization!
"""

import sys
import time
import numpy as np
import torch
from pathlib import Path


def main():
    print("=" * 80)
    print("STEVE-1 Walk Forward Demo with MineStudio")
    print("=" * 80)
    print()

    # Configuration
    use_minestudio = True  # Change to False to use MineDojo
    num_steps = 100
    seed = 42
    cond_scale = 6.0

    # Model paths
    model_path = Path("/home/neo/STEVE-1/data/weights/vpt/2x.model")
    weights_path = Path("/home/neo/STEVE-1/data/weights/steve1/steve1.weights")

    # Check if model files exist
    if not model_path.exists():
        print(f"✗ Model file not found: {model_path}")
        print("  Please download STEVE-1 models first.")
        return 1

    if not weights_path.exists():
        print(f"✗ Weights file not found: {weights_path}")
        print("  Please download STEVE-1 weights first.")
        return 1

    print(f"Configuration:")
    print(f"  Environment: {'MineStudio' if use_minestudio else 'MineDojo'}")
    print(f"  Steps: {num_steps}")
    print(f"  Seed: {seed}")
    print(f"  Conditioning scale: {cond_scale}")
    print(f"  Model: {model_path.name}")
    print(f"  Weights: {weights_path.name}")
    print()

    try:
        # Load agent, MineCLIP, and environment
        print("Loading STEVE-1 components...")
        print("This may take a minute for model loading...")
        print()

        from steve1.utils.mineclip_agent_env_utils import load_mineclip_agent_env

        start_time = time.time()
        agent, mineclip, env = load_mineclip_agent_env(
            str(model_path),
            str(weights_path),
            seed,
            cond_scale,
            use_minestudio=use_minestudio
        )
        load_time = time.time() - start_time

        print()
        print(f"✓ All components loaded in {load_time:.2f}s")
        print()

        # Embed the instruction "walk forward"
        print("Embedding instruction: 'walk forward'")
        instruction = "walk forward"

        # MineCLIP expects batch of text
        with torch.no_grad():
            text_embedding = mineclip.encode_text([instruction])
            # text_embedding shape: [1, embedding_dim]

        print(f"✓ Text embedded: {text_embedding.shape}")
        print()

        # Run agent
        print(f"Running agent for {num_steps} steps...")
        print("Press Ctrl+C to stop early")
        print()

        obs = env.reset()
        step_times = []

        for step in range(num_steps):
            step_start = time.time()

            # Get action from agent
            # Agent expects text embedding for conditioning
            minerl_action, agent_obs = agent.get_action(obs, text_embedding)

            # Execute action
            obs, reward, done, info = env.step(minerl_action)

            step_elapsed = time.time() - step_start
            step_times.append(step_elapsed)

            # Print progress
            if (step + 1) % 10 == 0:
                avg_fps = 1.0 / np.mean(step_times[-10:])
                print(f"  Step {step+1}/{num_steps} - {avg_fps:.2f} FPS (last 10 steps)")

            if done:
                print(f"  Episode ended at step {step+1}")
                obs = env.reset()

        print()
        print("✓ Demo completed!")
        print()

        # Statistics
        avg_step_time = np.mean(step_times)
        avg_fps = 1.0 / avg_step_time

        print("Performance Statistics:")
        print(f"  Total load time: {load_time:.2f}s")
        print(f"  Average step time: {avg_step_time*1000:.2f}ms")
        print(f"  Average FPS: {avg_fps:.2f}")
        print(f"  Total steps: {num_steps}")
        print()

        # Cleanup
        env.close()
        print("✓ Environment closed")

        print()
        print("=" * 80)
        print("SUCCESS! STEVE-1 agent walked forward using MineStudio!")
        print("=" * 80)

        return 0

    except KeyboardInterrupt:
        print()
        print("Interrupted by user")
        return 0

    except Exception as e:
        print()
        print(f"✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
