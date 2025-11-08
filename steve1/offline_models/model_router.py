"""
Offline Model Router for STEVE-1

Routes inference requests to appropriate local models based on task type:
- Nemotron (8083): Tool calling and action planning
- Hermes (8084): Strategic reasoning and decision making
- Celeste (8082): Fast reactive decisions

Provides OpenAI-compatible interface for drop-in replacement.
"""

import time
import json
import logging
from enum import Enum
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
import requests
from functools import lru_cache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TaskType(Enum):
    """Task types for model routing"""
    ACTION_PLANNING = "action_planning"  # Use Nemotron
    STRATEGIC = "strategic"              # Use Hermes
    REACTIVE = "reactive"                # Use Celeste
    GENERAL = "general"                  # Auto-route based on complexity


@dataclass
class ModelEndpoint:
    """Model endpoint configuration"""
    name: str
    host: str
    port: int
    specialization: str
    max_tokens: int
    timeout: float

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def health_url(self) -> str:
        return f"{self.url}/health"

    @property
    def completion_url(self) -> str:
        return f"{self.url}/v1/chat/completions"


class ModelRegistry:
    """Registry of available local models"""

    MODELS = {
        "nemotron": ModelEndpoint(
            name="nemotron",
            host="localhost",
            port=8083,
            specialization="tool_calling",
            max_tokens=4096,
            timeout=10.0
        ),
        "hermes": ModelEndpoint(
            name="hermes",
            host="localhost",
            port=8084,
            specialization="reasoning",
            max_tokens=8192,
            timeout=15.0
        ),
        "celeste": ModelEndpoint(
            name="celeste",
            host="localhost",
            port=8082,
            specialization="fast_response",
            max_tokens=2048,
            timeout=5.0
        ),
    }

    @classmethod
    def get(cls, model_name: str) -> ModelEndpoint:
        """Get model endpoint by name"""
        if model_name not in cls.MODELS:
            raise ValueError(f"Unknown model: {model_name}")
        return cls.MODELS[model_name]

    @classmethod
    def get_for_task(cls, task_type: TaskType) -> ModelEndpoint:
        """Get appropriate model for task type"""
        routing = {
            TaskType.ACTION_PLANNING: "nemotron",
            TaskType.STRATEGIC: "hermes",
            TaskType.REACTIVE: "celeste",
            TaskType.GENERAL: "hermes"  # Default to Hermes for general tasks
        }
        model_name = routing.get(task_type, "hermes")
        return cls.get(model_name)


class OfflineModelRouter:
    """Routes requests to offline local models with fallback and caching"""

    def __init__(
        self,
        primary_model: str = "nemotron",
        fallback_chain: Optional[List[str]] = None,
        enable_caching: bool = True,
        cache_ttl: int = 300  # 5 minutes
    ):
        """
        Initialize offline model router

        Args:
            primary_model: Primary model to use
            fallback_chain: Chain of fallback models if primary fails
            enable_caching: Enable response caching
            cache_ttl: Cache time-to-live in seconds
        """
        self.primary_model = ModelRegistry.get(primary_model)
        self.fallback_chain = [
            ModelRegistry.get(name) for name in (fallback_chain or ["hermes", "celeste"])
        ]
        self.enable_caching = enable_caching
        self.cache_ttl = cache_ttl
        self._cache: Dict[str, tuple[Any, float]] = {}

        # Performance tracking
        self.metrics = {
            "total_requests": 0,
            "cache_hits": 0,
            "model_failures": {},
            "average_latency": {}
        }

    def _check_health(self, model: ModelEndpoint) -> bool:
        """Check if model endpoint is healthy"""
        try:
            response = requests.get(model.health_url, timeout=2.0)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Health check failed for {model.name}: {e}")
            return False

    def _generate_cache_key(self, messages: List[Dict], **kwargs) -> str:
        """Generate cache key from request parameters"""
        # Create deterministic key from messages and parameters
        key_data = {
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 512)
        }
        return json.dumps(key_data, sort_keys=True)

    def _get_from_cache(self, cache_key: str) -> Optional[Dict]:
        """Get cached response if available and not expired"""
        if not self.enable_caching:
            return None

        if cache_key in self._cache:
            response, timestamp = self._cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                self.metrics["cache_hits"] += 1
                logger.debug(f"Cache hit for key: {cache_key[:50]}...")
                return response
            else:
                # Expired, remove from cache
                del self._cache[cache_key]

        return None

    def _set_cache(self, cache_key: str, response: Dict):
        """Store response in cache"""
        if self.enable_caching:
            self._cache[cache_key] = (response, time.time())

    def _call_model(
        self,
        model: ModelEndpoint,
        messages: List[Dict],
        **kwargs
    ) -> Dict:
        """Call model endpoint with retry logic"""
        start_time = time.time()

        try:
            # Prepare request
            request_data = {
                "messages": messages,
                "temperature": kwargs.get("temperature", 0.7),
                "max_tokens": kwargs.get("max_tokens", min(512, model.max_tokens)),
                "stream": False
            }

            # Add any additional parameters
            if "tools" in kwargs:
                request_data["tools"] = kwargs["tools"]
            if "tool_choice" in kwargs:
                request_data["tool_choice"] = kwargs["tool_choice"]

            # Make request
            response = requests.post(
                model.completion_url,
                json=request_data,
                timeout=model.timeout
            )
            response.raise_for_status()

            # Track latency
            latency = time.time() - start_time
            if model.name not in self.metrics["average_latency"]:
                self.metrics["average_latency"][model.name] = []
            self.metrics["average_latency"][model.name].append(latency)

            logger.info(f"Model {model.name} responded in {latency:.3f}s")

            return response.json()

        except Exception as e:
            logger.error(f"Error calling {model.name}: {e}")

            # Track failures
            if model.name not in self.metrics["model_failures"]:
                self.metrics["model_failures"][model.name] = 0
            self.metrics["model_failures"][model.name] += 1

            raise

    def chat_completion(
        self,
        messages: List[Dict],
        task_type: TaskType = TaskType.GENERAL,
        use_primary: bool = True,
        **kwargs
    ) -> Dict:
        """
        Generate chat completion using appropriate model

        Args:
            messages: List of message dicts with 'role' and 'content'
            task_type: Type of task for model routing
            use_primary: Whether to use primary model or route by task
            **kwargs: Additional parameters (temperature, max_tokens, etc)

        Returns:
            OpenAI-compatible response dict
        """
        self.metrics["total_requests"] += 1

        # Check cache first
        cache_key = self._generate_cache_key(messages, **kwargs)
        cached_response = self._get_from_cache(cache_key)
        if cached_response:
            return cached_response

        # Select model
        if use_primary:
            selected_model = self.primary_model
            model_chain = [selected_model] + self.fallback_chain
        else:
            selected_model = ModelRegistry.get_for_task(task_type)
            # Build fallback chain excluding selected model
            model_chain = [selected_model] + [
                m for m in self.fallback_chain if m.name != selected_model.name
            ]

        # Try models in chain
        last_error = None
        for model in model_chain:
            try:
                # Check health first
                if not self._check_health(model):
                    logger.warning(f"Model {model.name} unhealthy, trying next...")
                    continue

                # Call model
                logger.info(f"Routing to {model.name} for task type: {task_type.value}")
                response = self._call_model(model, messages, **kwargs)

                # Cache and return successful response
                self._set_cache(cache_key, response)
                return response

            except Exception as e:
                last_error = e
                logger.warning(f"Failed to get response from {model.name}: {e}")
                continue

        # All models failed
        raise RuntimeError(
            f"All models failed. Last error: {last_error}"
        )

    def get_metrics(self) -> Dict:
        """Get performance metrics"""
        metrics = self.metrics.copy()

        # Calculate average latencies
        avg_latency = {}
        for model, latencies in self.metrics["average_latency"].items():
            if latencies:
                avg_latency[model] = sum(latencies) / len(latencies)
        metrics["average_latency"] = avg_latency

        # Calculate cache hit rate
        if metrics["total_requests"] > 0:
            metrics["cache_hit_rate"] = (
                metrics["cache_hits"] / metrics["total_requests"]
            )

        return metrics

    def clear_cache(self):
        """Clear response cache"""
        self._cache.clear()
        logger.info("Response cache cleared")


class OpenAICompatibleWrapper:
    """
    OpenAI-compatible wrapper for offline models
    Drop-in replacement for openai.ChatCompletion
    """

    def __init__(
        self,
        router: Optional[OfflineModelRouter] = None,
        **router_kwargs
    ):
        """
        Initialize OpenAI-compatible wrapper

        Args:
            router: Existing router instance or None to create new one
            **router_kwargs: Arguments to pass to router if creating new one
        """
        self.router = router or OfflineModelRouter(**router_kwargs)

    def create(
        self,
        messages: List[Dict],
        model: str = "gpt-3.5-turbo",  # Ignored, kept for compatibility
        temperature: float = 0.7,
        max_tokens: int = 512,
        **kwargs
    ) -> Dict:
        """
        Create chat completion (OpenAI-compatible interface)

        Args:
            messages: List of message dicts
            model: Model name (ignored, kept for API compatibility)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters

        Returns:
            OpenAI-compatible response
        """
        # Determine task type from messages if possible
        task_type = self._infer_task_type(messages)

        return self.router.chat_completion(
            messages=messages,
            task_type=task_type,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    def _infer_task_type(self, messages: List[Dict]) -> TaskType:
        """Infer task type from message content"""
        if not messages:
            return TaskType.GENERAL

        # Get last user message
        last_message = None
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_message = msg.get("content", "")
                break

        if not last_message:
            return TaskType.GENERAL

        # Simple keyword-based inference
        lower_msg = last_message.lower()

        if any(kw in lower_msg for kw in ["plan", "action", "do", "execute", "tool", "function"]):
            return TaskType.ACTION_PLANNING
        elif any(kw in lower_msg for kw in ["think", "analyze", "reason", "why", "explain"]):
            return TaskType.STRATEGIC
        elif any(kw in lower_msg for kw in ["quick", "fast", "now", "immediate"]):
            return TaskType.REACTIVE

        return TaskType.GENERAL


# Convenience function for quick setup
def create_offline_client(**kwargs) -> OpenAICompatibleWrapper:
    """Create offline model client with default configuration"""
    return OpenAICompatibleWrapper(**kwargs)
