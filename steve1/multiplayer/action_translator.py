"""
Action Translator: MineRL → Minecraft Protocol
Translates STEVE-1's MineRL action space to MineFlayer bot commands.
"""

import numpy as np
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


class ActionTranslator:
    """Translates MineRL action dictionaries to Minecraft bot commands."""

    def __init__(self, tick_duration_ms: int = 50):
        """
        Initialize ActionTranslator.

        Args:
            tick_duration_ms: Duration of each action tick in milliseconds (default: 50ms)
        """
        self.tick_duration_ms = tick_duration_ms
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        logger.info(f"ActionTranslator initialized (tick: {tick_duration_ms}ms)")

    def translate(self, minerl_action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Translate a MineRL action to a Minecraft bot action.

        Args:
            minerl_action: MineRL-format action dictionary

        Returns:
            Bot action dictionary compatible with MineFlayer
        """
        # Initialize bot action with default values
        bot_action = {
            'forward': 0,
            'back': 0,
            'left': 0,
            'right': 0,
            'jump': 0,
            'sprint': 0,
            'sneak': 0,
            'camera': [self.current_yaw, self.current_pitch],
            'use': 0,
            'attack': 0,
            'hotbar': 0,
            'duration': self.tick_duration_ms
        }

        # Movement keys (direct 1:1 mapping)
        if 'forward' in minerl_action:
            bot_action['forward'] = int(minerl_action['forward'])
        if 'back' in minerl_action:
            bot_action['back'] = int(minerl_action['back'])
        if 'left' in minerl_action:
            bot_action['left'] = int(minerl_action['left'])
        if 'right' in minerl_action:
            bot_action['right'] = int(minerl_action['right'])

        # Jump, sprint, sneak (direct 1:1 mapping)
        if 'jump' in minerl_action:
            bot_action['jump'] = int(minerl_action['jump'])
        if 'sprint' in minerl_action:
            bot_action['sprint'] = int(minerl_action['sprint'])
        if 'sneak' in minerl_action:
            bot_action['sneak'] = int(minerl_action['sneak'])

        # Camera (relative deltas → absolute angles)
        if 'camera' in minerl_action:
            camera = minerl_action['camera']
            if isinstance(camera, (list, tuple, np.ndarray)) and len(camera) == 2:
                # MineRL camera is [pitch_delta, yaw_delta] in degrees
                pitch_delta = float(camera[0])
                yaw_delta = float(camera[1])

                # Update absolute angles (convert to radians)
                self.current_pitch += np.radians(pitch_delta)
                self.current_yaw += np.radians(yaw_delta)

                # Clamp pitch to [-90°, 90°] and wrap yaw to [-180°, 180°]
                self.current_pitch = np.clip(self.current_pitch, -np.pi/2, np.pi/2)
                self.current_yaw = np.arctan2(np.sin(self.current_yaw), np.cos(self.current_yaw))

                bot_action['camera'] = [self.current_yaw, self.current_pitch]

        # Use and attack (direct 1:1 mapping)
        if 'use' in minerl_action:
            bot_action['use'] = int(minerl_action['use'])
        if 'attack' in minerl_action:
            bot_action['attack'] = int(minerl_action['attack'])

        # Hotbar (1-9 → 0-8 indexing)
        for i in range(1, 10):
            hotbar_key = f'hotbar.{i}'
            if hotbar_key in minerl_action and minerl_action[hotbar_key]:
                bot_action['hotbar'] = i - 1
                break

        logger.debug(f"Translated: {minerl_action} → {bot_action}")
        return bot_action

    def reset_camera(self):
        """Reset camera angles to zero."""
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        logger.debug("Camera angles reset to zero")
