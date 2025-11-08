"""
World State Monitor for STEVE-1

Tracks agent state and environment context from MineDojo observations.
Provides structured game context for decision making.
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class GameContext:
    """
    Complete game context for decision making

    Extracted from MineDojo observations and maintained across steps.
    """
    # Agent state
    inventory: Dict[str, int] = field(default_factory=dict)
    health: float = 20.0
    hunger: float = 20.0
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0  # Camera horizontal angle
    pitch: float = 0.0  # Camera vertical angle

    # Environment state
    nearby_entities: List[str] = field(default_factory=list)
    time_of_day: str = "day"
    weather: str = "clear"
    biome: str = "plains"
    light_level: int = 15

    # Observable blocks (in view or nearby)
    visible_blocks: List[str] = field(default_factory=list)
    nearby_blocks: Dict[str, int] = field(default_factory=dict)

    # Derived state
    is_on_ground: bool = True
    is_in_water: bool = False
    is_in_lava: bool = False

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            "inventory": self.inventory,
            "health": self.health,
            "hunger": self.hunger,
            "position": self.position,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "nearby_entities": self.nearby_entities,
            "time_of_day": self.time_of_day,
            "weather": self.weather,
            "biome": self.biome,
            "light_level": self.light_level,
            "visible_blocks": self.visible_blocks,
            "is_on_ground": self.is_on_ground,
            "is_in_water": self.is_in_water,
            "is_in_lava": self.is_in_lava,
        }

    def summary(self) -> str:
        """Generate human-readable summary"""
        return (
            f"Position: {self.position}, Health: {self.health}/20, "
            f"Inventory: {len(self.inventory)} items, "
            f"Nearby: {self.nearby_entities[:3]}"
        )


class WorldStateMonitor:
    """
    Monitor and track world state from MineDojo observations

    Maintains history of observations and provides context for decision making.
    """

    def __init__(self, history_size: int = 100):
        """
        Initialize world state monitor

        Args:
            history_size: Number of historical observations to keep
        """
        self.history_size = history_size
        self.observation_history: deque = deque(maxlen=history_size)
        self.context_history: deque = deque(maxlen=history_size)
        self.current_context: Optional[GameContext] = None

    def update(self, observation: Dict) -> GameContext:
        """
        Update world state from MineDojo observation

        Args:
            observation: MineDojo observation dictionary

        Returns:
            Updated GameContext
        """
        # Store observation in history
        self.observation_history.append(observation)

        # Extract context
        context = self._extract_context(observation)

        # Store in history
        self.context_history.append(context)
        self.current_context = context

        return context

    def _extract_context(self, obs: Dict) -> GameContext:
        """Extract GameContext from MineDojo observation"""
        context = GameContext()

        # Parse inventory
        context.inventory = self._parse_inventory(obs)

        # Parse life stats
        life_stats = obs.get('life_stats', {})
        context.health = float(life_stats.get('life', 20.0))
        context.hunger = float(life_stats.get('food', 20.0))

        # Parse location
        location_stats = obs.get('location_stats', {})
        pos = location_stats.get('pos', {'x': 0, 'y': 0, 'z': 0})
        context.position = (
            float(pos.get('x', 0)),
            float(pos.get('y', 0)),
            float(pos.get('z', 0))
        )
        context.yaw = float(location_stats.get('yaw', 0))
        context.pitch = float(location_stats.get('pitch', 0))

        # Parse entities
        context.nearby_entities = self._parse_entities(obs)

        # Parse environment
        context.time_of_day = self._get_time_of_day(obs)
        context.biome = obs.get('biome', 'plains')

        # Parse blocks
        context.visible_blocks = self._parse_visible_blocks(obs)

        # Parse derived state
        context.is_on_ground = obs.get('is_on_ground', True)
        context.is_in_water = obs.get('is_in_water', False)
        context.is_in_lava = obs.get('is_in_lava', False)

        logger.debug(f"Updated context: {context.summary()}")

        return context

    def _parse_inventory(self, obs: Dict) -> Dict[str, int]:
        """Parse inventory from observation"""
        inventory = {}

        # MineDojo provides inventory as list of slots
        inv_data = obs.get('inventory', {})

        if isinstance(inv_data, dict):
            # Format: {slot_id: {name: str, quantity: int, ...}}
            for slot_id, item_data in inv_data.items():
                if isinstance(item_data, dict):
                    name = item_data.get('name', item_data.get('type', 'unknown'))
                    quantity = item_data.get('quantity', item_data.get('count', 1))
                    if name and name != 'air' and name != 'none':
                        inventory[name] = inventory.get(name, 0) + quantity

        elif isinstance(inv_data, list):
            # Format: [{name: str, quantity: int}, ...]
            for item in inv_data:
                if isinstance(item, dict):
                    name = item.get('name', item.get('type'))
                    quantity = item.get('quantity', item.get('count', 1))
                    if name and name != 'air' and name != 'none':
                        inventory[name] = inventory.get(name, 0) + quantity

        return inventory

    def _parse_entities(self, obs: Dict) -> List[str]:
        """Parse nearby entities from observation"""
        entities = []

        entities_data = obs.get('entities', [])
        if isinstance(entities_data, list):
            for entity in entities_data:
                if isinstance(entity, dict):
                    entity_type = entity.get('name', entity.get('type', 'unknown'))
                    if entity_type and entity_type != 'unknown':
                        entities.append(entity_type)
                elif isinstance(entity, str):
                    entities.append(entity)

        return entities

    def _get_time_of_day(self, obs: Dict) -> str:
        """Determine time of day from observation"""
        # Minecraft day cycle: 0-23999 ticks
        # 0 = dawn, 6000 = noon, 12000 = dusk, 18000 = midnight
        time_ticks = obs.get('time', 0)

        if 0 <= time_ticks < 6000:
            return "morning"
        elif 6000 <= time_ticks < 12000:
            return "day"
        elif 12000 <= time_ticks < 18000:
            return "evening"
        else:
            return "night"

    def _parse_visible_blocks(self, obs: Dict) -> List[str]:
        """Parse visible blocks from observation"""
        visible = []

        # If voxel data is available
        voxels = obs.get('voxels', {})
        if isinstance(voxels, dict):
            block_names = voxels.get('block_name', [])
            if isinstance(block_names, list):
                visible = [b for b in block_names if b and b != 'air']

        return visible

    def get_position_delta(self, steps_back: int = 1) -> Tuple[float, float, float]:
        """
        Calculate position change over last N steps

        Args:
            steps_back: Number of steps to look back

        Returns:
            (dx, dy, dz) position delta
        """
        if len(self.context_history) < steps_back + 1:
            return (0.0, 0.0, 0.0)

        current = self.context_history[-1]
        previous = self.context_history[-(steps_back + 1)]

        dx = current.position[0] - previous.position[0]
        dy = current.position[1] - previous.position[1]
        dz = current.position[2] - previous.position[2]

        return (dx, dy, dz)

    def is_stuck(self, threshold: float = 0.1, steps: int = 20) -> bool:
        """
        Detect if agent is stuck (not moving)

        Args:
            threshold: Minimum movement distance
            steps: Number of steps to check

        Returns:
            True if stuck, False otherwise
        """
        if len(self.context_history) < steps:
            return False

        # Check total movement over last N steps
        dx, dy, dz = self.get_position_delta(steps)
        distance = (dx**2 + dy**2 + dz**2) ** 0.5

        is_stuck = distance < threshold
        if is_stuck:
            logger.warning(f"Agent stuck! Movement: {distance:.3f} over {steps} steps")

        return is_stuck

    def has_item(self, item_name: str, min_quantity: int = 1) -> bool:
        """
        Check if agent has item in inventory

        Args:
            item_name: Name of item to check
            min_quantity: Minimum quantity required

        Returns:
            True if has item, False otherwise
        """
        if not self.current_context:
            return False

        return self.current_context.inventory.get(item_name, 0) >= min_quantity

    def is_dangerous(self) -> bool:
        """
        Check if current situation is dangerous

        Returns:
            True if dangerous, False otherwise
        """
        if not self.current_context:
            return False

        # Low health
        if self.current_context.health < 4.0:
            return True

        # Hostile mobs nearby
        hostile_mobs = [
            "zombie", "skeleton", "creeper", "spider",
            "enderman", "witch", "slime"
        ]
        if any(mob in self.current_context.nearby_entities for mob in hostile_mobs):
            return True

        # In lava
        if self.current_context.is_in_lava:
            return True

        return False

    def get_metrics(self) -> Dict:
        """Get monitoring metrics"""
        return {
            "observations_tracked": len(self.observation_history),
            "contexts_tracked": len(self.context_history),
            "current_health": self.current_context.health if self.current_context else 0,
            "current_position": self.current_context.position if self.current_context else (0, 0, 0),
            "inventory_size": len(self.current_context.inventory) if self.current_context else 0,
        }

    def reset(self):
        """Reset monitor state"""
        self.observation_history.clear()
        self.context_history.clear()
        self.current_context = None
        logger.info("World state monitor reset")
