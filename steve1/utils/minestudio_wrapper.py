"""
MineStudio Environment Wrapper for STEVE-1 Compatibility

This wrapper makes MineStudio's MinecraftSim compatible with the MineRL interface
expected by STEVE-1, providing 3x faster simulation than MineDojo.

MineStudio advantages:
- 3x faster simulation speed
- No Gradle compilation delays
- Pre-integrated STEVE-1 models
- Active development and support
"""

import gym
from gym import spaces
import numpy as np


class MineStudioToMineRLWrapper(gym.Env):
    """
    Wraps MineStudio environment to provide MineRL-compatible interface.

    This allows STEVE-1 to work with MineStudio's faster simulation engine
    while maintaining compatibility with existing code.
    """

    def __init__(self, image_size=(640, 360), **kwargs):
        """
        Initialize MineStudio wrapper.

        Args:
            image_size: Tuple of (width, height) for observation images
            **kwargs: Additional arguments to pass to MinecraftSim
        """
        super().__init__()

        # Import MineStudio here to allow optional dependency
        try:
            from minestudio.simulator import MinecraftSim
        except ImportError:
            raise ImportError(
                "MineStudio is not installed. Install with:\n"
                "  pip install minestudio\n"
                "Or run: bash install_minestudio.sh"
            )

        # Extract resolution
        self.image_width, self.image_height = image_size

        # MineStudio uses (height, width) format for obs_size
        obs_size = (self.image_height, self.image_width)

        # Create MineStudio sim
        # MinecraftSim is gymnasium-compatible by default
        self.sim = MinecraftSim(
            obs_size=obs_size,
            render_size=obs_size,
            **kwargs
        )

        # Define action space to match MineRL's expected actions
        # MineStudio uses a similar action space structure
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

        # Define observation space - MineStudio returns HWC format
        self.observation_space = spaces.Dict({
            'pov': spaces.Box(
                low=0,
                high=255,
                shape=(self.image_height, self.image_width, 3),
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
        # MineStudio returns (obs, info) tuple - gymnasium style
        obs, info = self.sim.reset()
        return self._format_observation(obs)

    def step(self, action):
        """
        Execute an action in the environment.

        Args:
            action: Dict of actions matching the action_space

        Returns:
            observation, reward, done, info tuple
        """
        # Convert MineRL-style action dict to MineStudio format
        minestudio_action = self._convert_action(action)

        # Execute in MineStudio (returns gymnasium-style 5-tuple)
        obs, reward, terminated, truncated, info = self.sim.step(minestudio_action)

        # Convert to MineRL-style 4-tuple (done = terminated or truncated)
        done = terminated or truncated

        # Format observation to match STEVE-1 expectations
        formatted_obs = self._format_observation(obs)

        return formatted_obs, reward, done, info

    def _convert_action(self, action):
        """
        Convert MineRL action format to MineStudio action format.

        MineStudio expects a dict with specific action keys.
        The format is very similar to MineRL, so minimal conversion needed.
        """
        # MineStudio action format is similar to MineRL
        # We can mostly pass through, but ensure all keys are present
        minestudio_action = {
            'camera': action.get('camera', np.array([0.0, 0.0], dtype=np.float32)),
            'forward': action.get('forward', 0),
            'back': action.get('back', 0),
            'left': action.get('left', 0),
            'right': action.get('right', 0),
            'jump': action.get('jump', 0),
            'sneak': action.get('sneak', 0),
            'sprint': action.get('sprint', 0),
            'use': action.get('use', 0),
            'attack': action.get('attack', 0),
            'drop': action.get('drop', 0),
        }

        # Handle hotbar selections
        for i in range(1, 10):
            key = f'hotbar.{i}'
            if key in action and action[key] > 0:
                minestudio_action[key] = action[key]

        # Handle other keys
        for key in ['ESC', 'inventory', 'pickItem', 'swapHands']:
            if key in action:
                minestudio_action[key] = action[key]

        return minestudio_action

    def _format_observation(self, obs):
        """
        Format MineStudio observation to match STEVE-1 expectations.

        MineStudio returns observations in a dict format.
        STEVE-1 expects {'pov': CHW_image}

        Args:
            obs: MineStudio observation dict or array

        Returns:
            Dict with 'pov' key containing RGB image in CHW format
        """
        # MineStudio observations are typically in a dict with 'image' key
        if isinstance(obs, dict):
            # Try to extract the image from various possible keys
            if 'image' in obs:
                rgb_hwc = obs['image']
            elif 'rgb' in obs:
                rgb_hwc = obs['rgb']
            elif 'pov' in obs:
                rgb_hwc = obs['pov']
            else:
                # If no recognized key, try to find an array
                for key, value in obs.items():
                    if isinstance(value, np.ndarray) and value.ndim == 3:
                        rgb_hwc = value
                        break
                else:
                    raise ValueError(f"Could not find image in observation dict with keys: {obs.keys()}")
        elif isinstance(obs, np.ndarray):
            rgb_hwc = obs
        else:
            raise ValueError(f"Unexpected observation type: {type(obs)}")

        # Ensure we have HWC format
        if rgb_hwc.ndim != 3:
            raise ValueError(f"Expected 3D array, got shape {rgb_hwc.shape}")

        # Keep HWC format - cv2.resize and MineRL expect this
        # Don't transpose to CHW - that breaks cv2.resize
        return {'pov': rgb_hwc}

    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        # MineStudio may handle seeding differently
        if hasattr(self.sim, 'seed'):
            self.sim.seed(seed)
        return [seed]

    def close(self):
        """Close the environment and clean up resources."""
        if hasattr(self.sim, 'close'):
            self.sim.close()

    def render(self, mode='rgb_array'):
        """Render the environment."""
        if hasattr(self.sim, 'render'):
            return self.sim.render()
        # If render not available, return last observation
        return None


def make_minestudio_env(**env_kwargs):
    """
    Factory function to create a MineStudio environment with MineRL-compatible interface.

    Args:
        **env_kwargs: Environment configuration (fov_range, resolution, etc.)

    Returns:
        MineStudioToMineRLWrapper instance
    """
    # Extract resolution from env_kwargs
    resolution = env_kwargs.get('resolution', [640, 360])
    image_size = tuple(resolution)

    # Filter out MineRL-specific kwargs that MineStudio doesn't use
    # Keep kwargs that might be compatible
    minestudio_kwargs = {}

    # Add any MineStudio-specific kwargs here if needed
    # For now, we'll pass minimal configuration

    return MineStudioToMineRLWrapper(image_size=image_size, **minestudio_kwargs)
