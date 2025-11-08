"""
Unit tests for ActionTranslator
Tests MineRL → Minecraft protocol action translation.
"""

import unittest
import numpy as np
from steve1.multiplayer.action_translator import ActionTranslator


class TestActionTranslator(unittest.TestCase):
    """Test suite for ActionTranslator."""

    def setUp(self):
        """Create a fresh translator for each test."""
        self.translator = ActionTranslator(tick_duration_ms=50)

    def test_movement_keys_direct_mapping(self):
        """Test 1: Movement keys map 1:1 from MineRL to bot actions."""
        minerl_action = {
            'forward': 1,
            'back': 0,
            'left': 1,
            'right': 0,
            'jump': 1,
            'sprint': 0,
            'sneak': 1
        }

        bot_action = self.translator.translate(minerl_action)

        self.assertEqual(bot_action['forward'], 1)
        self.assertEqual(bot_action['back'], 0)
        self.assertEqual(bot_action['left'], 1)
        self.assertEqual(bot_action['right'], 0)
        self.assertEqual(bot_action['jump'], 1)
        self.assertEqual(bot_action['sprint'], 0)
        self.assertEqual(bot_action['sneak'], 1)

    def test_camera_relative_to_absolute_conversion(self):
        """Test 2: Camera deltas convert to absolute angles correctly."""
        # First action: look right 10 degrees, look up 5 degrees
        action1 = {'camera': [5.0, 10.0]}  # [pitch_delta, yaw_delta] in degrees
        bot1 = self.translator.translate(action1)

        # Verify angles are in radians and accumulated
        expected_yaw = np.radians(10.0)
        expected_pitch = np.radians(5.0)
        self.assertAlmostEqual(bot1['camera'][0], expected_yaw, places=5)
        self.assertAlmostEqual(bot1['camera'][1], expected_pitch, places=5)

        # Second action: continue turning
        action2 = {'camera': [0.0, 15.0]}
        bot2 = self.translator.translate(action2)

        # Yaw should accumulate
        expected_yaw = np.radians(25.0)
        expected_pitch = np.radians(5.0)
        self.assertAlmostEqual(bot2['camera'][0], expected_yaw, places=5)
        self.assertAlmostEqual(bot2['camera'][1], expected_pitch, places=5)

    def test_camera_pitch_clamping(self):
        """Test 3: Pitch is clamped to [-90°, 90°]."""
        # Try to look up beyond vertical limit
        action = {'camera': [100.0, 0.0]}  # 100 degrees up
        bot = self.translator.translate(action)

        # Should clamp to 90 degrees (π/2 radians)
        self.assertAlmostEqual(bot['camera'][1], np.pi/2, places=5)

        # Reset and try looking down beyond limit
        self.translator.reset_camera()
        action = {'camera': [-100.0, 0.0]}  # 100 degrees down
        bot = self.translator.translate(action)

        # Should clamp to -90 degrees (-π/2 radians)
        self.assertAlmostEqual(bot['camera'][1], -np.pi/2, places=5)

    def test_camera_yaw_wrapping(self):
        """Test 4: Yaw wraps around at ±180°."""
        # Turn 200 degrees right
        action = {'camera': [0.0, 200.0]}
        bot = self.translator.translate(action)

        # Should wrap to equivalent angle in [-180°, 180°] range
        # 200° wraps to -160°
        expected_yaw = np.radians(-160.0)
        self.assertAlmostEqual(bot['camera'][0], expected_yaw, places=4)

    def test_hotbar_indexing_conversion(self):
        """Test 5: Hotbar slots convert from 1-9 to 0-8."""
        # Test slot 1
        action1 = {'hotbar.1': 1}
        bot1 = self.translator.translate(action1)
        self.assertEqual(bot1['hotbar'], 0)

        # Test slot 5
        action5 = {'hotbar.5': 1}
        bot5 = self.translator.translate(action5)
        self.assertEqual(bot5['hotbar'], 4)

        # Test slot 9
        action9 = {'hotbar.9': 1}
        bot9 = self.translator.translate(action9)
        self.assertEqual(bot9['hotbar'], 8)

    def test_hotbar_first_nonzero_priority(self):
        """Test 6: When multiple hotbar slots are set, use first non-zero."""
        action = {
            'hotbar.1': 0,
            'hotbar.2': 1,
            'hotbar.3': 1,
            'hotbar.4': 1
        }
        bot = self.translator.translate(action)

        # Should use hotbar.2 (first non-zero), which maps to index 1
        self.assertEqual(bot['hotbar'], 1)

    def test_use_and_attack_mapping(self):
        """Test 7: Use and attack actions map correctly."""
        action = {
            'use': 1,
            'attack': 1
        }
        bot = self.translator.translate(action)

        self.assertEqual(bot['use'], 1)
        self.assertEqual(bot['attack'], 1)

    def test_empty_action_returns_default(self):
        """Test 8: Empty action returns default values."""
        action = {}
        bot = self.translator.translate(action)

        # Verify all defaults
        self.assertEqual(bot['forward'], 0)
        self.assertEqual(bot['back'], 0)
        self.assertEqual(bot['left'], 0)
        self.assertEqual(bot['right'], 0)
        self.assertEqual(bot['jump'], 0)
        self.assertEqual(bot['sprint'], 0)
        self.assertEqual(bot['sneak'], 0)
        self.assertEqual(bot['use'], 0)
        self.assertEqual(bot['attack'], 0)
        self.assertEqual(bot['hotbar'], 0)
        self.assertEqual(bot['camera'], [0.0, 0.0])
        self.assertEqual(bot['duration'], 50)

    def test_camera_reset(self):
        """Test 9: Camera reset zeroes angles."""
        # Move camera
        action = {'camera': [10.0, 20.0]}
        self.translator.translate(action)

        # Reset
        self.translator.reset_camera()

        # Verify reset
        action2 = {}
        bot = self.translator.translate(action2)
        self.assertEqual(bot['camera'], [0.0, 0.0])

    def test_numpy_array_camera_input(self):
        """Test 10: Camera input as numpy array works correctly."""
        action = {'camera': np.array([5.0, 10.0])}
        bot = self.translator.translate(action)

        expected_yaw = np.radians(10.0)
        expected_pitch = np.radians(5.0)
        self.assertAlmostEqual(bot['camera'][0], expected_yaw, places=5)
        self.assertAlmostEqual(bot['camera'][1], expected_pitch, places=5)

    def test_complex_action_combination(self):
        """Test 11: Complex action with multiple components."""
        action = {
            'forward': 1,
            'left': 1,
            'jump': 1,
            'sprint': 1,
            'camera': [5.0, -10.0],
            'attack': 1,
            'hotbar.3': 1
        }
        bot = self.translator.translate(action)

        # Verify all components
        self.assertEqual(bot['forward'], 1)
        self.assertEqual(bot['left'], 1)
        self.assertEqual(bot['jump'], 1)
        self.assertEqual(bot['sprint'], 1)
        self.assertEqual(bot['attack'], 1)
        self.assertEqual(bot['hotbar'], 2)
        self.assertAlmostEqual(bot['camera'][0], np.radians(-10.0), places=5)
        self.assertAlmostEqual(bot['camera'][1], np.radians(5.0), places=5)

    def test_tick_duration_preserved(self):
        """Test 12: Tick duration is preserved in output."""
        translator_100ms = ActionTranslator(tick_duration_ms=100)
        action = {'forward': 1}
        bot = translator_100ms.translate(action)

        self.assertEqual(bot['duration'], 100)


if __name__ == '__main__':
    unittest.main()
