"""
MineDojo Environment Wrapper for STEVE-1 Compatibility

This wrapper makes MineDojo's MineDojoSim compatible with the MineRL interface
expected by STEVE-1, avoiding the need to build MineRL from source.
"""

import gym
from gym import spaces
import numpy as np
from minedojo.sim import MineDojoSim


class MineDojoToMineRLWrapper(gym.Env):
    """
    Wraps MineDojo environment to provide MineRL-compatible interface.

    This allows STEVE-1 to work with MineDojo without requiring MineRL installation.
    """

    def __init__(self, image_size=(640, 360), **kwargs):
        """
        Initialize MineDojo wrapper.

        Args:
            image_size: Tuple of (width, height) for observation images
            **kwargs: Additional arguments to pass to MineDojoSim
        """
        super().__init__()

        # Extract resolution if provided in kwargs
        self.image_width, self.image_height = image_size

        # Create MineDojo sim with appropriate settings
        self.sim = MineDojoSim(
            image_size=image_size,
            use_voxel=False,
            use_depth=False,
            use_lidar=False,
            event_level_control=True,
            **kwargs
        )

        # Define action space to match MineRL's expected actions
        self.action_space = spaces.Dict({
            "ESC": spaces.Discrete(2),
            "attack": spaces.Discrete(2),
            "back": spaces.Discrete(2),
            "camera": spaces.Box(low=-180.0, high=180.0, shape=(2,), dtype=np.float32),
            "drop": spaces.Discrete(2),
            "forward": spaces.Discrete(2),
            "hotbar.1": spaces.Discrete(2),
            "hotbar.2": spaces.Discrete(2),
            "hotbar.3": spaces.Discrete(2),
            "hotbar.4": spaces.Discrete(2),
            "hotbar.5": spaces.Discrete(2),
            "hotbar.6": spaces.Discrete(2),
            "hotbar.7": spaces.Discrete(2),
            "hotbar.8": spaces.Discrete(2),
            "hotbar.9": spaces.Discrete(2),
            "inventory": spaces.Discrete(2),
            "jump": spaces.Discrete(2),
            "left": spaces.Discrete(2),
            "pickItem": spaces.Discrete(2),
            "right": spaces.Discrete(2),
            "sneak": spaces.Discrete(2),
            "sprint": spaces.Discrete(2),
            "swapHands": spaces.Discrete(2),
            "use": spaces.Discrete(2)
        })

        # Define observation space (HWC format as expected by MineRL)
        self.observation_space = spaces.Dict({
            'pov': spaces.Box(
                low=0,
                high=255,
                shape=(self.image_height, self.image_width, 3),  # HWC format
                dtype=np.uint8
            )
        })

        # Create mock task object for compatibility with validate_env
        self.task = type('obj', (object,), {
            'fov_range': [70, 70],
            'gamma_range': [2, 2],
            'guiscale_range': [1, 1],
            'resolution': [self.image_width, self.image_height],
            'cursor_size_range': [16.0, 16.0],
        })()

    def reset(self):
        """Reset the environment and return initial observation."""
        obs = self.sim.reset()
        return self._format_observation(obs)

    def step(self, action):
        """
        Execute an action in the environment.

        Args:
            action: Dict of actions matching the action_space

        Returns:
            observation, reward, done, info tuple
        """
        # Convert MineRL-style action dict to MineDojo commands
        minedojo_action = self._convert_action(action)

        # Execute in MineDojo
        obs, reward, done, info = self.sim.step(minedojo_action)

        # Format observation to match MineRL expectations
        formatted_obs = self._format_observation(obs)

        return formatted_obs, reward, done, info

    def _convert_action(self, action):
        """
        Convert MineRL action format to MineDojo action format.

        MineDojo requires ALL actionables to be present in the action dict.
        For event_level_control=True, this includes: camera, smelt, craft,
        craft_with_table, forward, back, left, right, jump, sneak, sprint,
        use, attack, drop, equip, place
        """
        # Start with ALL required actionables for event_level_control=True
        minedojo_action = {
            'camera': np.array([0.0, 0.0], dtype=np.float32),
            'forward': 0,
            'back': 0,
            'left': 0,
            'right': 0,
            'jump': 0,
            'sneak': 0,
            'sprint': 0,
            'use': 0,
            'attack': 0,
            'drop': 0,
            # Complex actions - use "none" as default (not empty list)
            'smelt': 'none',
            'craft': 'none',
            'craft_with_table': 'none',
            'equip': 'none',
            'place': 'none',
        }

        # Direct mappings for actions present in both
        action_mappings = {
            'forward': 'forward',
            'back': 'back',
            'left': 'left',
            'right': 'right',
            'jump': 'jump',
            'sneak': 'sneak',
            'sprint': 'sprint',
            'attack': 'attack',
            'use': 'use',
            'drop': 'drop',
        }

        # Copy values from MineRL action to MineDojo action
        for minerl_key, minedojo_key in action_mappings.items():
            if minerl_key in action:
                minedojo_action[minedojo_key] = action[minerl_key]

        # Handle camera movements
        if 'camera' in action:
            minedojo_action['camera'] = action['camera']

        # Handle hotbar selections (only if non-zero)
        for i in range(1, 10):
            key = f'hotbar.{i}'
            if key in action and action[key] > 0:
                minedojo_action[key] = action[key]

        return minedojo_action

    def _format_observation(self, obs):
        """
        Format MineDojo observation to match STEVE-1 expectations.

        Args:
            obs: MineDojo observation dict

        Returns:
            Dict with 'pov' (image), 'inventory', and 'location_stats' keys
        """
        if not isinstance(obs, dict):
            return obs

        formatted_obs = {}

        # Handle RGB -> POV conversion
        if 'rgb' in obs:
            rgb_chw = obs['rgb']
            if rgb_chw.ndim == 3 and rgb_chw.shape[0] in [1, 3, 4]:  # Channels first
                rgb_hwc = np.transpose(rgb_chw, (1, 2, 0))  # CHW -> HWC
                formatted_obs['pov'] = rgb_hwc
            else:
                formatted_obs['pov'] = rgb_chw

        # Pass through inventory (needed by programmatic_eval.py)
        if 'inventory' in obs:
            formatted_obs['inventory'] = obs['inventory']

        # Convert location_stats format
        # MineDojo: location_stats['pos'] = [x, y, z]
        # STEVE-1 expects: location_stats['xpos'], location_stats['zpos']
        if 'location_stats' in obs:
            location_stats = obs['location_stats'].copy()
            if 'pos' in location_stats:
                pos = location_stats['pos']
                location_stats['xpos'] = pos[0]  # x coordinate
                location_stats['ypos'] = pos[1]  # y coordinate
                location_stats['zpos'] = pos[2]  # z coordinate
            formatted_obs['location_stats'] = location_stats

        return formatted_obs

    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        self.sim.seed(seed)
        return [seed]

    def close(self):
        """Close the environment and clean up resources."""
        self.sim.close()

    def render(self, mode='rgb_array'):
        """Render the environment."""
        return self.sim.render(mode=mode)


def make_minedojo_env(**env_kwargs):
    """
    Factory function to create a MineDojo environment with MineRL-compatible interface.

    Args:
        **env_kwargs: Environment configuration (fov_range, resolution, etc.)

    Returns:
        MineDojoToMineRLWrapper instance
    """
    # Extract resolution from env_kwargs
    resolution = env_kwargs.get('resolution', [640, 360])
    image_size = tuple(resolution)

    # Remove MineRL-specific kwargs that MineDojo doesn't use
    minedojo_kwargs = {}

    # MineDojo doesn't use these MineRL-specific settings directly,
    # but we store them for validation

    return MineDojoToMineRLWrapper(image_size=image_size, **minedojo_kwargs)
