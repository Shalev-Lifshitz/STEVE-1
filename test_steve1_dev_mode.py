#!/usr/bin/env python3
"""
STEVE-1 Development Mode Test

Tests STEVE-1 agent and MineCLIP without requiring full Minecraft environment.
Useful for model development, debugging, and testing without environment build issues.
"""

import sys
import traceback
import numpy as np
import torch


def test_mineclip_loading():
    """Test MineCLIP model loading."""
    print("=" * 60)
    print("TEST 1: MineCLIP Loading")
    print("=" * 60)

    try:
        from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig

        print("Loading MineCLIP model...")
        mineclip = load_mineclip_wconfig()
        print("✓ MineCLIP loaded successfully")

        # Test text encoding
        test_prompts = [
            "walk forward",
            "mine a tree",
            "build a house",
            "find diamonds"
        ]

        print(f"\nTesting text encoding with {len(test_prompts)} prompts...")
        embeddings = mineclip.encode_text(test_prompts)
        print(f"✓ Text encoding successful")
        print(f"  Embedding shape: {embeddings.shape}")
        print(f"  Embedding dtype: {embeddings.dtype}")
        print(f"  Embedding device: {embeddings.device}")

        return mineclip

    except Exception as e:
        print(f"✗ Failed to load MineCLIP: {e}")
        traceback.print_exc()
        return None


def test_agent_loading():
    """Test STEVE-1 agent loading without environment."""
    print("\n" + "=" * 60)
    print("TEST 2: STEVE-1 Agent Loading")
    print("=" * 60)

    try:
        from steve1.utils.mineclip_agent_env_utils import load_model_parameters
        from steve1.MineRLConditionalAgent import MineRLConditionalAgent
        from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
        from steve1.config import DEVICE
        import os

        # Check for model weights
        model_file = 'weights/vpt/2x.model'
        weights_file = 'weights/steve1/steve1.weights'

        print(f"Checking for model files...")
        print(f"  Model config: {model_file} - {'✓' if os.path.exists(model_file) else '✗ NOT FOUND'}")
        print(f"  Model weights: {weights_file} - {'✓' if os.path.exists(weights_file) else '✗ NOT FOUND'}")

        if not os.path.exists(model_file):
            print(f"\n✗ Model config file not found: {model_file}")
            print("Please download STEVE-1 weights first.")
            return None

        if not os.path.exists(weights_file):
            print(f"\n✗ Model weights file not found: {weights_file}")
            print("Please download STEVE-1 weights first.")
            return None

        print("\nLoading model parameters...")
        agent_policy_kwargs, agent_pi_head_kwargs = load_model_parameters(model_file)
        print("✓ Model parameters loaded")

        print("\nCreating minimal environment for agent initialization...")
        # Create minimal wrapper without calling reset()
        env = MineDojoToMineRLWrapper(image_size=(640, 360))
        print("✓ Minimal environment created")

        print(f"\nCreating agent on device: {DEVICE}...")
        agent = MineRLConditionalAgent(
            env,
            device=DEVICE,
            policy_kwargs=agent_policy_kwargs,
            pi_head_kwargs=agent_pi_head_kwargs
        )
        print("✓ Agent created")

        print("\nLoading agent weights...")
        agent.load_weights(weights_file)
        print("✓ Agent weights loaded")

        print("\nResetting agent with cond_scale=6.0...")
        agent.reset(cond_scale=6.0)
        print("✓ Agent reset complete")

        # Don't close env as it's never been reset
        print("\n✓ Agent loaded successfully (without environment reset)")

        return agent

    except Exception as e:
        print(f"✗ Failed to load agent: {e}")
        traceback.print_exc()
        return None


def test_agent_inference(agent, mineclip):
    """Test agent inference with synthetic observation."""
    print("\n" + "=" * 60)
    print("TEST 3: Agent Inference (Synthetic Observation)")
    print("=" * 60)

    try:
        print("Creating synthetic observation (blank frame)...")
        # Create synthetic observation matching expected format
        obs = {
            'pov': np.zeros((360, 640, 3), dtype=np.uint8)  # Blank black frame
        }
        print(f"✓ Observation shape: {obs['pov'].shape}")

        print("\nEncoding text prompt: 'walk forward'...")
        text_prompt = "walk forward"
        mineclip_embed = mineclip.encode_text([text_prompt])[0]
        print(f"✓ Text embedding shape: {mineclip_embed.shape}")

        print("\nGetting agent action...")
        # Convert to tensor format expected by agent
        action = agent.get_action(obs, mineclip_embed)
        print("✓ Action generated successfully")

        # Display action
        print("\nGenerated Action:")
        if isinstance(action, dict):
            for key, value in action.items():
                if isinstance(value, np.ndarray):
                    print(f"  {key}: {value}")
                else:
                    print(f"  {key}: {value}")
        else:
            print(f"  Action type: {type(action)}")

        return True

    except Exception as e:
        print(f"✗ Failed agent inference: {e}")
        traceback.print_exc()
        return False


def test_multiple_prompts(agent, mineclip):
    """Test agent with multiple text prompts."""
    print("\n" + "=" * 60)
    print("TEST 4: Multiple Text Prompts")
    print("=" * 60)

    prompts = [
        "walk forward",
        "turn left",
        "jump",
        "mine a tree",
        "collect wood"
    ]

    try:
        print(f"Testing {len(prompts)} different prompts...\n")

        # Synthetic observation
        obs = {'pov': np.zeros((360, 640, 3), dtype=np.uint8)}

        for i, prompt in enumerate(prompts, 1):
            print(f"{i}. Prompt: '{prompt}'")

            # Encode text
            mineclip_embed = mineclip.encode_text([prompt])[0]

            # Get action
            action = agent.get_action(obs, mineclip_embed)

            # Show key actions
            key_actions = ['forward', 'back', 'left', 'right', 'jump', 'attack']
            active = [k for k in key_actions if k in action and action[k] > 0]

            if active:
                print(f"   Active actions: {', '.join(active)}")
            else:
                print(f"   No key actions active")

            if 'camera' in action:
                camera = action['camera']
                if isinstance(camera, np.ndarray):
                    print(f"   Camera: [{camera[0]:.2f}, {camera[1]:.2f}]")

            print()

        print("✓ All prompts processed successfully")
        return True

    except Exception as e:
        print(f"✗ Failed multiple prompts test: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests in development mode."""
    print("\n" + "=" * 60)
    print("STEVE-1 Development Mode Test Suite")
    print("(No Minecraft environment required)")
    print("=" * 60 + "\n")

    results = []

    # Test 1: Load MineCLIP
    mineclip = test_mineclip_loading()
    results.append(("MineCLIP Loading", mineclip is not None))

    if mineclip is None:
        print("\n✗ Cannot continue - MineCLIP failed to load")
        sys.exit(1)

    # Test 2: Load Agent
    agent = test_agent_loading()
    results.append(("Agent Loading", agent is not None))

    if agent is None:
        print("\n✗ Cannot continue - Agent failed to load")
        print("\nNote: Make sure you have downloaded STEVE-1 weights:")
        print("  weights/vpt/2x.model")
        print("  weights/steve1/steve1.weights")
        sys.exit(1)

    # Test 3: Agent Inference
    inference_ok = test_agent_inference(agent, mineclip)
    results.append(("Agent Inference", inference_ok))

    # Test 4: Multiple Prompts
    if inference_ok:
        prompts_ok = test_multiple_prompts(agent, mineclip)
        results.append(("Multiple Prompts", prompts_ok))

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")

    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)

    print(f"\nPassed: {passed_count}/{total_count}")

    if passed_count == total_count:
        print("\n" + "=" * 60)
        print("✓ SUCCESS: STEVE-1 Development Mode Working!")
        print("=" * 60)
        print("\nYou can now:")
        print("1. Test agent inference with synthetic observations")
        print("2. Develop MineCLIP text conditioning")
        print("3. Debug agent behavior without environment")
        print("\nTo run in full Minecraft environment:")
        print("- Install Java 8 JDK: sudo apt install openjdk-8-jdk")
        print("- See MINERL_ENVIRONMENT_SOLUTION.md for details")
        sys.exit(0)
    else:
        print(f"\n✗ {total_count - passed_count} test(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
