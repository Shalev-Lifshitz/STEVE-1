"""
Performance Optimization for Offline Models

Implements caching, batching, and latency optimization for real-time gameplay.
"""

import time
import logging
import asyncio
import hashlib
from typing import Dict, List, Optional, Any
from collections import OrderedDict
from dataclasses import dataclass, field
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """Cache entry with metadata"""
    response: Dict
    timestamp: float
    hit_count: int = 0
    latency: float = 0.0


class SmartCache:
    """
    Smart LRU cache with TTL and adaptive eviction

    Features:
    - LRU eviction policy
    - Time-to-live (TTL) expiration
    - Hit count tracking
    - Size-based eviction
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl: int = 300,  # 5 minutes
        enable_metrics: bool = True
    ):
        """
        Initialize smart cache

        Args:
            max_size: Maximum number of entries
            ttl: Time-to-live in seconds
            enable_metrics: Enable metrics tracking
        """
        self.max_size = max_size
        self.ttl = ttl
        self.enable_metrics = enable_metrics

        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.metrics = {
            "total_requests": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "expirations": 0
        }

    def _generate_key(self, messages: List[Dict], **kwargs) -> str:
        """Generate cache key from request parameters"""
        key_data = {
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 512),
            "model": kwargs.get("model", "default")
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()

    def get(
        self,
        messages: List[Dict],
        **kwargs
    ) -> Optional[Dict]:
        """
        Get cached response

        Args:
            messages: Input messages
            **kwargs: Additional parameters

        Returns:
            Cached response or None
        """
        if self.enable_metrics:
            self.metrics["total_requests"] += 1

        key = self._generate_key(messages, **kwargs)

        if key in self._cache:
            entry = self._cache[key]

            # Check TTL
            if time.time() - entry.timestamp > self.ttl:
                # Expired
                del self._cache[key]
                if self.enable_metrics:
                    self.metrics["expirations"] += 1
                    self.metrics["misses"] += 1
                return None

            # Move to end (most recently used)
            self._cache.move_to_end(key)
            entry.hit_count += 1

            if self.enable_metrics:
                self.metrics["hits"] += 1

            logger.debug(f"Cache hit (hits: {entry.hit_count})")
            return entry.response

        if self.enable_metrics:
            self.metrics["misses"] += 1

        return None

    def set(
        self,
        messages: List[Dict],
        response: Dict,
        latency: float = 0.0,
        **kwargs
    ):
        """
        Store response in cache

        Args:
            messages: Input messages
            response: Response to cache
            latency: Request latency
            **kwargs: Additional parameters
        """
        key = self._generate_key(messages, **kwargs)

        # Check size limit
        if len(self._cache) >= self.max_size and key not in self._cache:
            # Evict least recently used
            evicted_key = next(iter(self._cache))
            del self._cache[evicted_key]
            if self.enable_metrics:
                self.metrics["evictions"] += 1

        # Store entry
        self._cache[key] = CacheEntry(
            response=response,
            timestamp=time.time(),
            latency=latency
        )

        logger.debug(f"Cached response (size: {len(self._cache)})")

    def clear(self):
        """Clear all cache entries"""
        self._cache.clear()
        logger.info("Cache cleared")

    def get_stats(self) -> Dict:
        """Get cache statistics"""
        stats = self.metrics.copy()

        if stats["total_requests"] > 0:
            stats["hit_rate"] = stats["hits"] / stats["total_requests"]
        else:
            stats["hit_rate"] = 0.0

        stats["size"] = len(self._cache)
        stats["max_size"] = self.max_size

        return stats


class RequestBatcher:
    """
    Batches multiple requests for efficient processing

    Useful for batching similar requests to reduce overhead.
    """

    def __init__(
        self,
        batch_size: int = 4,
        batch_timeout: float = 0.1  # 100ms
    ):
        """
        Initialize request batcher

        Args:
            batch_size: Maximum batch size
            batch_timeout: Maximum time to wait for batch
        """
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout

        self._pending_requests: List[Dict] = []
        self._batch_ready = asyncio.Event()

    async def add_request(self, request: Dict) -> int:
        """
        Add request to batch

        Args:
            request: Request to add

        Returns:
            Request ID in batch
        """
        self._pending_requests.append(request)
        request_id = len(self._pending_requests) - 1

        # Trigger batch processing if full
        if len(self._pending_requests) >= self.batch_size:
            self._batch_ready.set()

        return request_id

    async def get_batch(self) -> List[Dict]:
        """
        Get next batch of requests

        Returns:
            List of batched requests
        """
        # Wait for batch to be ready or timeout
        try:
            await asyncio.wait_for(
                self._batch_ready.wait(),
                timeout=self.batch_timeout
            )
        except asyncio.TimeoutError:
            pass

        # Get pending requests
        batch = self._pending_requests.copy()
        self._pending_requests.clear()
        self._batch_ready.clear()

        return batch


class LatencyOptimizer:
    """
    Optimizes request latency through various techniques

    Features:
    - Response streaming
    - Parallel requests
    - Timeout management
    - Adaptive timeouts
    """

    def __init__(
        self,
        base_timeout: float = 5.0,
        enable_adaptive: bool = True
    ):
        """
        Initialize latency optimizer

        Args:
            base_timeout: Base timeout in seconds
            enable_adaptive: Enable adaptive timeout adjustment
        """
        self.base_timeout = base_timeout
        self.enable_adaptive = enable_adaptive

        self._latency_history: Dict[str, List[float]] = {}
        self._timeout_multiplier = 1.5  # Safety factor

    def get_timeout(self, model_name: str) -> float:
        """
        Get timeout for model based on history

        Args:
            model_name: Model name

        Returns:
            Timeout in seconds
        """
        if not self.enable_adaptive or model_name not in self._latency_history:
            return self.base_timeout

        # Calculate adaptive timeout from history
        history = self._latency_history[model_name]
        if not history:
            return self.base_timeout

        # Use 95th percentile + safety factor
        sorted_latencies = sorted(history)
        p95_index = int(len(sorted_latencies) * 0.95)
        p95_latency = sorted_latencies[p95_index]

        adaptive_timeout = p95_latency * self._timeout_multiplier

        return max(adaptive_timeout, self.base_timeout)

    def record_latency(self, model_name: str, latency: float):
        """
        Record latency for adaptive timeout

        Args:
            model_name: Model name
            latency: Request latency
        """
        if model_name not in self._latency_history:
            self._latency_history[model_name] = []

        history = self._latency_history[model_name]
        history.append(latency)

        # Keep only recent history (last 100 requests)
        if len(history) > 100:
            self._latency_history[model_name] = history[-100:]

    def get_stats(self) -> Dict:
        """Get latency statistics"""
        stats = {}

        for model_name, history in self._latency_history.items():
            if history:
                stats[model_name] = {
                    "mean": sum(history) / len(history),
                    "min": min(history),
                    "max": max(history),
                    "samples": len(history),
                    "timeout": self.get_timeout(model_name)
                }

        return stats


class PerformanceMonitor:
    """
    Monitors and reports performance metrics

    Tracks:
    - Request latencies
    - Cache performance
    - Model utilization
    - Error rates
    """

    def __init__(self):
        """Initialize performance monitor"""
        self.metrics = {
            "requests": {
                "total": 0,
                "success": 0,
                "failed": 0
            },
            "latency": {
                "total": 0.0,
                "count": 0,
                "by_model": {}
            },
            "cache": {},
            "errors": {}
        }

        self.start_time = time.time()

    def record_request(
        self,
        model_name: str,
        latency: float,
        success: bool,
        error: Optional[str] = None
    ):
        """
        Record request metrics

        Args:
            model_name: Model used
            latency: Request latency
            success: Whether request succeeded
            error: Error message if failed
        """
        # Update request counts
        self.metrics["requests"]["total"] += 1
        if success:
            self.metrics["requests"]["success"] += 1
        else:
            self.metrics["requests"]["failed"] += 1

        # Update latency
        self.metrics["latency"]["total"] += latency
        self.metrics["latency"]["count"] += 1

        if model_name not in self.metrics["latency"]["by_model"]:
            self.metrics["latency"]["by_model"][model_name] = {
                "total": 0.0,
                "count": 0
            }

        model_latency = self.metrics["latency"]["by_model"][model_name]
        model_latency["total"] += latency
        model_latency["count"] += 1

        # Record errors
        if error:
            if error not in self.metrics["errors"]:
                self.metrics["errors"][error] = 0
            self.metrics["errors"][error] += 1

    def update_cache_stats(self, cache_stats: Dict):
        """Update cache statistics"""
        self.metrics["cache"] = cache_stats

    def get_report(self) -> Dict:
        """
        Get performance report

        Returns:
            Performance metrics report
        """
        report = {
            "uptime": time.time() - self.start_time,
            "requests": self.metrics["requests"].copy()
        }

        # Calculate average latencies
        if self.metrics["latency"]["count"] > 0:
            report["average_latency"] = (
                self.metrics["latency"]["total"] /
                self.metrics["latency"]["count"]
            )
        else:
            report["average_latency"] = 0.0

        # Model-specific latencies
        model_latencies = {}
        for model, data in self.metrics["latency"]["by_model"].items():
            if data["count"] > 0:
                model_latencies[model] = data["total"] / data["count"]

        report["model_latencies"] = model_latencies

        # Cache stats
        report["cache"] = self.metrics["cache"]

        # Error summary
        report["errors"] = self.metrics["errors"].copy()

        # Calculate success rate
        total = report["requests"]["total"]
        if total > 0:
            report["success_rate"] = report["requests"]["success"] / total
        else:
            report["success_rate"] = 0.0

        # Requests per second
        if report["uptime"] > 0:
            report["requests_per_second"] = total / report["uptime"]
        else:
            report["requests_per_second"] = 0.0

        return report

    def reset(self):
        """Reset all metrics"""
        self.metrics = {
            "requests": {"total": 0, "success": 0, "failed": 0},
            "latency": {"total": 0.0, "count": 0, "by_model": {}},
            "cache": {},
            "errors": {}
        }
        self.start_time = time.time()
        logger.info("Performance metrics reset")
