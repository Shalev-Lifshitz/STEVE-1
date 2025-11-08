import pickle

import gym
import torch

from steve1.MineRLConditionalAgent import MineRLConditionalAgent
from steve1.VPT.agent import ENV_KWARGS
from steve1.config import MINECLIP_CONFIG, DEVICE
from steve1.mineclip_code.load_mineclip import load


def load_model_parameters(path_to_model_file):
    agent_parameters = pickle.load(open(path_to_model_file, "rb"))
    policy_kwargs = agent_parameters["model"]["args"]["net"]["args"]
    pi_head_kwargs = agent_parameters["model"]["args"]["pi_head_opts"]
    pi_head_kwargs["temperature"] = float(pi_head_kwargs["temperature"])
    return policy_kwargs, pi_head_kwargs


def load_mineclip_wconfig():
    print('Loading MineClip...')
    return load(MINECLIP_CONFIG, device=DEVICE)


def make_env(seed, use_minestudio=True):
    """
    Create Minecraft environment.

    Args:
        seed: Random seed for reproducibility
        use_minestudio: If True, use MineStudio (3x faster). If False, use MineDojo.

    Returns:
        Initialized Minecraft environment
    """
    if use_minestudio:
        from steve1.utils.minestudio_wrapper import make_minestudio_env
        print('Loading MineStudio environment (3x faster than MineDojo)...')
        env = make_minestudio_env(**ENV_KWARGS)
    else:
        from steve1.utils.minedojo_wrapper import make_minedojo_env
        print('Loading MineDojo environment (MineRL-compatible)...')
        env = make_minedojo_env(**ENV_KWARGS)

    print('Starting new env...')
    env.reset()
    if seed is not None:
        print(f'Setting seed to {seed}...')
        env.seed(seed)
    return env


def make_agent(in_model, in_weights, cond_scale, use_minestudio=True):
    """
    Create STEVE-1 agent.

    Args:
        in_model: Path to model file
        in_weights: Path to weights file
        cond_scale: Conditioning scale for agent
        use_minestudio: If True, use MineStudio. If False, use MineDojo.

    Returns:
        Initialized agent
    """
    print(f'Loading agent with cond_scale {cond_scale}...')
    agent_policy_kwargs, agent_pi_head_kwargs = load_model_parameters(in_model)

    if use_minestudio:
        from steve1.utils.minestudio_wrapper import make_minestudio_env
        env = make_minestudio_env(**ENV_KWARGS)
    else:
        from steve1.utils.minedojo_wrapper import make_minedojo_env
        env = make_minedojo_env(**ENV_KWARGS)

    # Make conditional agent
    agent = MineRLConditionalAgent(env, device='cuda', policy_kwargs=agent_policy_kwargs,
                                   pi_head_kwargs=agent_pi_head_kwargs)
    agent.load_weights(in_weights)
    agent.reset(cond_scale=cond_scale)
    env.close()
    return agent


def load_mineclip_agent_env(in_model, in_weights, seed, cond_scale, use_minestudio=True):
    """
    Load MineCLIP, agent, and environment.

    Args:
        in_model: Path to model file
        in_weights: Path to weights file
        seed: Random seed
        cond_scale: Conditioning scale
        use_minestudio: If True, use MineStudio (3x faster). If False, use MineDojo.

    Returns:
        agent, mineclip, env tuple
    """
    mineclip = load_mineclip_wconfig()
    agent = make_agent(in_model, in_weights, cond_scale=cond_scale, use_minestudio=use_minestudio)
    env = make_env(seed, use_minestudio=use_minestudio)
    return agent, mineclip, env
