"""
STEVE-1 Multiplayer Agent Runner
Runs STEVE-1 agent with multiplayer bridge to MineFlayer bot.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch

from steve1.multiplayer.bridge import MinecraftBridge
from steve1.multiplayer.action_translator import ActionTranslator
from steve1.utils.minedojo_wrapper import MineDojoToMineRLWrapper
from steve1.utils.mineclip_agent_env_utils import load_mineclip_wconfig, make_agent
from steve1.data.text_alignment.vae import load_vae_model
from steve1.utils.embed_utils import get_prior_embed
from steve1.config import PRIOR_INFO, DEVICE

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run STEVE-1 agent with multiplayer bridge")
    parser.add_argument('--in_model', type=str, default='data/weights/vpt/2x.model')
    parser.add_argument('--in_weights', type=str, default='data/weights/steve1/steve1.weights')
    parser.add_argument('--prior_weights', type=str, default='data/weights/steve1/steve1_prior.pt')
    parser.add_argument('--text_prompt', type=str, default='walk forward')
    parser.add_argument('--gameplay_length', type=int, default=100)
    parser.add_argument('--bridge_host', type=str, default='localhost')
    parser.add_argument('--bridge_port', type=int, default=3000)
    parser.add_argument('--cond_scale', type=float, default=6.0)

    args = parser.parse_args()

    logger.info("🚀 Starting STEVE-1 Multiplayer Agent")
    logger.info(f"Text Prompt: '{args.text_prompt}'")
    logger.info(f"Gameplay Length: {args.gameplay_length} steps")

    # Initialize components
    logger.info("Loading MineDojo environment...")
    env = MineDojoToMineRLWrapper(image_size=(160, 256))
    logger.info("✅ MineDojo environment created")

    logger.info("Loading STEVE-1 agent...")
    agent = make_agent(args.in_model, args.in_weights, cond_scale=args.cond_scale, use_minestudio=False)
    logger.info("✅ STEVE-1 agent loaded")

    logger.info("Loading MineCLIP and prior...")
    mineclip = load_mineclip_wconfig()
    prior = load_vae_model(PRIOR_INFO)
    prompt_embed = get_prior_embed(args.text_prompt, mineclip, prior, DEVICE)
    logger.info("✅ Text prompt encoded")

    translator = ActionTranslator(tick_duration_ms=50)
    logger.info("✅ Action translator ready")

    bridge = MinecraftBridge(host=args.bridge_host, port=args.bridge_port)
    if not bridge.connect():
        logger.error("❌ Failed to connect to bridge server")
        logger.error("Make sure bridge-server.js is running:")
        logger.error("  cd steve1-bot && npm run bridge")
        return 1
    logger.info("✅ Connected to bridge server")

    try:
        obs = env.reset()

        logger.info(f"\n{'='*60}")
        logger.info("Starting agent execution")
        logger.info(f"{'='*60}\n")

        for step in range(args.gameplay_length):
            # Get action from STEVE-1 agent
            minerl_action = agent.get_action(obs, prompt_embed)

            # Translate to bot action format
            bot_action = translator.translate(minerl_action)

            # Send to bridge server
            if not bridge.send_action(bot_action):
                logger.warning(f"⚠️  Step {step}: Failed to send action, skipping")
                continue

            # Execute in local MineDojo for observation
            obs, reward, done, info = env.step(minerl_action)

            if step % 10 == 0:
                logger.info(f"Step {step}/{args.gameplay_length}: Action sent successfully")

            if done:
                logger.info("Episode finished early (done=True)")
                obs = env.reset()

        logger.info(f"\n{'='*60}")
        logger.info(f"✅ Completed {args.gameplay_length} steps successfully!")
        logger.info(f"{'='*60}\n")

    except KeyboardInterrupt:
        logger.info("\n⚠️  Interrupted by user")
    except Exception as e:
        logger.error(f"❌ Error during execution: {e}", exc_info=True)
        return 1
    finally:
        bridge.close()
        env.close()
        logger.info("✅ Cleanup complete")

    return 0


if __name__ == "__main__":
    sys.exit(main())
