"""
Prompt Generator for STEVE-1 World Builder

Converts tactical plans into STEVE-1-compatible text prompts using
template-based generation with context awareness.
"""

import logging
import random
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ActionType(Enum):
    """Types of actions for template selection"""
    MOVEMENT = "movement"
    BUILDING = "building"
    GATHERING = "gathering"
    INTERACTION = "interaction"
    OBSERVATION = "observation"


@dataclass
class PromptTemplate:
    """Template for generating prompts"""
    action_type: ActionType
    templates: List[str]
    required_params: List[str]
    optional_params: List[str]

    def format(self, **kwargs) -> str:
        """Format template with parameters"""
        # Check required params
        for param in self.required_params:
            if param not in kwargs:
                raise ValueError(f"Missing required parameter: {param}")

        # Select random template for variety
        template = random.choice(self.templates)

        # Format with kwargs
        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Template parameter not provided: {e}")


class PromptGenerator:
    """
    Generates STEVE-1-compatible prompts from tactical plans

    Uses template-based approach with context awareness to create
    natural language prompts that STEVE-1 can execute effectively.
    """

    # Movement templates
    MOVEMENT_TEMPLATES = PromptTemplate(
        action_type=ActionType.MOVEMENT,
        templates=[
            "walk {direction}",
            "move {direction} for {distance} blocks",
            "go {direction} while looking {look_direction}",
            "navigate {direction}",
            "walk {direction} and {action}"
        ],
        required_params=["direction"],
        optional_params=["distance", "look_direction", "action"]
    )

    # Building templates
    BUILDING_TEMPLATES = PromptTemplate(
        action_type=ActionType.BUILDING,
        templates=[
            "place {block_type}",
            "build a {structure} using {material}",
            "create a {width}x{height} {structure} of {material}",
            "build {structure} with {material}",
            "place {count} {block_type} blocks",
            "construct {structure}"
        ],
        required_params=["block_type"],
        optional_params=["structure", "material", "width", "height", "count"]
    )

    # Gathering templates
    GATHERING_TEMPLATES = PromptTemplate(
        action_type=ActionType.GATHERING,
        templates=[
            "chop down the tree and collect wood",
            "mine {block_type} blocks",
            "break and collect {material}",
            "gather {count} {material}",
            "collect {material} from {source}",
            "break {block_type}, pick up {material}"
        ],
        required_params=["material"],
        optional_params=["block_type", "count", "source"]
    )

    # Interaction templates
    INTERACTION_TEMPLATES = PromptTemplate(
        action_type=ActionType.INTERACTION,
        templates=[
            "break the {block_type}",
            "use {tool} on {target}",
            "open {container}",
            "attack {entity}",
            "right-click on {target}",
            "interact with {target}"
        ],
        required_params=["target"],
        optional_params=["block_type", "tool", "container", "entity"]
    )

    # Observation templates
    OBSERVATION_TEMPLATES = PromptTemplate(
        action_type=ActionType.OBSERVATION,
        templates=[
            "look at the {target}",
            "look {direction}",
            "scan the area for {target}",
            "observe {target}",
            "look around"
        ],
        required_params=[],
        optional_params=["target", "direction"]
    )

    def __init__(self):
        """Initialize prompt generator with template registry"""
        self.templates = {
            ActionType.MOVEMENT: self.MOVEMENT_TEMPLATES,
            ActionType.BUILDING: self.BUILDING_TEMPLATES,
            ActionType.GATHERING: self.GATHERING_TEMPLATES,
            ActionType.INTERACTION: self.INTERACTION_TEMPLATES,
            ActionType.OBSERVATION: self.OBSERVATION_TEMPLATES,
        }

    def generate(
        self,
        action_type: ActionType,
        **params
    ) -> str:
        """
        Generate prompt from action type and parameters

        Args:
            action_type: Type of action to generate prompt for
            **params: Parameters to fill template

        Returns:
            Generated prompt string
        """
        template = self.templates.get(action_type)
        if not template:
            raise ValueError(f"Unknown action type: {action_type}")

        try:
            prompt = template.format(**params)
            logger.debug(f"Generated prompt: {prompt}")
            return prompt
        except ValueError as e:
            logger.error(f"Failed to generate prompt: {e}")
            # Return fallback
            return self._get_fallback_prompt(action_type, params)

    def generate_from_description(
        self,
        description: str,
        context: Optional[Dict] = None
    ) -> str:
        """
        Generate prompt from natural language description

        Uses keyword matching to determine action type and extract parameters.

        Args:
            description: Natural language task description
            context: Optional context for better prompt generation

        Returns:
            STEVE-1-compatible prompt
        """
        description_lower = description.lower()

        # Detect action type
        action_type = self._detect_action_type(description_lower)

        # Extract parameters
        params = self._extract_parameters(description_lower, action_type, context)

        # Generate prompt
        return self.generate(action_type, **params)

    def generate_building_sequence(
        self,
        structure: str,
        material: str,
        dimensions: Optional[Tuple[int, int, int]] = None
    ) -> List[str]:
        """
        Generate sequence of prompts for building a structure

        Args:
            structure: Type of structure (wall, platform, tower, etc.)
            material: Building material to use
            dimensions: Optional (width, height, depth) dimensions

        Returns:
            List of prompts in execution order
        """
        prompts = []

        if structure == "wall":
            width, height, _ = dimensions or (5, 5, 1)
            prompts.append(f"build a {height}-block high wall using {material}")

        elif structure == "platform":
            width, _, depth = dimensions or (5, 1, 5)
            prompts.append(f"build a {width}x{depth} platform of {material}")

        elif structure == "pillar":
            _, height, _ = dimensions or (1, 10, 1)
            prompts.append(f"build a {height}-block high pillar of {material}")

        elif structure == "room":
            width, height, depth = dimensions or (5, 5, 5)
            prompts.extend([
                f"build {height}-block walls in a {width}x{depth} square of {material}",
                f"build a {width}x{depth} roof of {material}"
            ])

        elif structure == "tower":
            width, height, depth = dimensions or (3, 20, 3)
            floors = height // 5
            for i in range(floors):
                prompts.append(f"build floor {i+1} of tower using {material}")

        else:
            # Generic building prompt
            prompts.append(f"build a {structure} using {material}")

        return prompts

    def _detect_action_type(self, description: str) -> ActionType:
        """Detect action type from description using keywords"""
        # Building keywords
        if any(kw in description for kw in ["build", "place", "construct", "wall", "platform", "house"]):
            return ActionType.BUILDING

        # Gathering keywords
        if any(kw in description for kw in ["gather", "collect", "mine", "chop", "break", "get"]):
            return ActionType.GATHERING

        # Movement keywords
        if any(kw in description for kw in ["walk", "move", "go", "navigate", "forward", "back"]):
            return ActionType.MOVEMENT

        # Observation keywords
        if any(kw in description for kw in ["look", "observe", "scan", "watch", "see"]):
            return ActionType.OBSERVATION

        # Interaction keywords
        if any(kw in description for kw in ["use", "attack", "open", "interact", "right-click"]):
            return ActionType.INTERACTION

        # Default to movement
        return ActionType.MOVEMENT

    def _extract_parameters(
        self,
        description: str,
        action_type: ActionType,
        context: Optional[Dict] = None
    ) -> Dict:
        """Extract parameters from description for template"""
        params = {}

        # Common materials
        materials = ["wood", "stone", "dirt", "cobblestone", "planks", "oak", "brick"]
        for material in materials:
            if material in description:
                params["material"] = material
                params["block_type"] = material
                break

        # Directions
        directions = ["forward", "back", "left", "right", "north", "south", "east", "west"]
        for direction in directions:
            if direction in description:
                params["direction"] = direction
                break

        # Look directions
        look_dirs = ["up", "down", "sky", "ground"]
        for look_dir in look_dirs:
            if look_dir in description:
                params["look_direction"] = look_dir
                break

        # Structures
        structures = ["wall", "platform", "pillar", "tower", "room", "house", "roof"]
        for structure in structures:
            if structure in description:
                params["structure"] = structure
                break

        # Extract numbers for dimensions
        import re
        numbers = re.findall(r'\d+', description)
        if numbers:
            if len(numbers) >= 2:
                params["width"] = numbers[0]
                params["height"] = numbers[1]
            elif len(numbers) == 1:
                if action_type == ActionType.MOVEMENT:
                    params["distance"] = numbers[0]
                elif action_type == ActionType.GATHERING:
                    params["count"] = numbers[0]
                else:
                    params["height"] = numbers[0]

        # Add defaults for required params if missing
        if action_type == ActionType.MOVEMENT and "direction" not in params:
            params["direction"] = "forward"

        if action_type == ActionType.BUILDING and "block_type" not in params:
            params["block_type"] = context.get("default_material", "dirt") if context else "dirt"

        if action_type == ActionType.GATHERING and "material" not in params:
            params["material"] = "wood"

        if action_type == ActionType.INTERACTION and "target" not in params:
            params["target"] = "block"

        return params

    def _get_fallback_prompt(self, action_type: ActionType, params: Dict) -> str:
        """Generate fallback prompt when template generation fails"""
        fallbacks = {
            ActionType.MOVEMENT: "walk forward",
            ActionType.BUILDING: "place dirt block",
            ActionType.GATHERING: "gather wood",
            ActionType.INTERACTION: "break block",
            ActionType.OBSERVATION: "look around",
        }
        return fallbacks.get(action_type, "continue")

    def validate_prompt(self, prompt: str) -> bool:
        """
        Validate that prompt is STEVE-1 compatible

        Checks:
        - Length (too long prompts may not work well)
        - Contains valid action verbs
        - Reasonable complexity

        Args:
            prompt: Prompt to validate

        Returns:
            True if valid, False otherwise
        """
        # Check length
        if len(prompt) > 100:
            logger.warning(f"Prompt too long ({len(prompt)} chars): {prompt}")
            return False

        # Check for valid action verbs
        valid_verbs = [
            "walk", "move", "go", "navigate",
            "build", "place", "construct",
            "gather", "collect", "mine", "chop", "break",
            "look", "observe", "scan",
            "use", "attack", "open", "interact"
        ]

        has_valid_verb = any(verb in prompt.lower() for verb in valid_verbs)
        if not has_valid_verb:
            logger.warning(f"No valid action verb in prompt: {prompt}")
            return False

        return True


# Convenience function
def generate_prompt(description: str, context: Optional[Dict] = None) -> str:
    """
    Generate STEVE-1 prompt from description

    Args:
        description: Natural language task description
        context: Optional context for better generation

    Returns:
        STEVE-1-compatible prompt
    """
    generator = PromptGenerator()
    return generator.generate_from_description(description, context)
