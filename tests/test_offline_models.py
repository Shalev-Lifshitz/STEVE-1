"""
Test suite for offline model integration
"""

import pytest
import time
from typing import Dict, List

from steve1.offline_models import (
    OfflineModelRouter,
    OpenAICompatibleWrapper,
    ModelRegistry,
    TaskType,
    create_offline_client,
    STEVE1OfflineAdapter,
    create_steve1_offline_agent
)
from steve1.offline_models.steve1_adapter import GameContext
from steve1.offline_models.optimization import (
    SmartCache,
    LatencyOptimizer,
    PerformanceMonitor
)


class TestModelRegistry:
    """Test model registry"""

    def test_get_model(self):
        """Test getting model by name"""
        nemotron = ModelRegistry.get("nemotron")
        assert nemotron.name == "nemotron"
        assert nemotron.port == 8083
        assert nemotron.specialization == "tool_calling"

    def test_get_invalid_model(self):
        """Test getting invalid model raises error"""
        with pytest.raises(ValueError):
            ModelRegistry.get("invalid_model")

    def test_get_for_task(self):
        """Test getting model for task type"""
        model = ModelRegistry.get_for_task(TaskType.ACTION_PLANNING)
        assert model.name == "nemotron"

        model = ModelRegistry.get_for_task(TaskType.STRATEGIC)
        assert model.name == "hermes"

        model = ModelRegistry.get_for_task(TaskType.REACTIVE)
        assert model.name == "celeste"


class TestOfflineModelRouter:
    """Test offline model router"""

    def test_initialization(self):
        """Test router initialization"""
        router = OfflineModelRouter(
            primary_model="nemotron",
            fallback_chain=["hermes", "celeste"]
        )

        assert router.primary_model.name == "nemotron"
        assert len(router.fallback_chain) == 2
        assert router.fallback_chain[0].name == "hermes"

    def test_cache_key_generation(self):
        """Test cache key generation"""
        router = OfflineModelRouter()

        messages1 = [{"role": "user", "content": "test"}]
        messages2 = [{"role": "user", "content": "test"}]
        messages3 = [{"role": "user", "content": "different"}]

        key1 = router._generate_cache_key(messages1)
        key2 = router._generate_cache_key(messages2)
        key3 = router._generate_cache_key(messages3)

        # Same messages should produce same key
        assert key1 == key2

        # Different messages should produce different key
        assert key1 != key3

    @pytest.mark.integration
    def test_chat_completion(self):
        """Test chat completion (requires running servers)"""
        router = OfflineModelRouter(primary_model="nemotron")

        messages = [
            {"role": "user", "content": "What is 2+2?"}
        ]

        try:
            response = router.chat_completion(
                messages=messages,
                task_type=TaskType.GENERAL,
                max_tokens=64
            )

            assert "choices" in response
            assert len(response["choices"]) > 0
            assert "message" in response["choices"][0]
            assert "content" in response["choices"][0]["message"]

        except RuntimeError as e:
            pytest.skip(f"Server not available: {e}")

    def test_metrics_tracking(self):
        """Test metrics are tracked correctly"""
        router = OfflineModelRouter()

        metrics = router.get_metrics()

        assert "total_requests" in metrics
        assert "cache_hits" in metrics
        assert "model_failures" in metrics
        assert "average_latency" in metrics


class TestOpenAICompatibleWrapper:
    """Test OpenAI-compatible wrapper"""

    def test_initialization(self):
        """Test wrapper initialization"""
        wrapper = OpenAICompatibleWrapper()
        assert wrapper.router is not None

    def test_task_type_inference(self):
        """Test task type inference from messages"""
        wrapper = OpenAICompatibleWrapper()

        # Action planning
        messages = [{"role": "user", "content": "Plan the next action"}]
        task_type = wrapper._infer_task_type(messages)
        assert task_type == TaskType.ACTION_PLANNING

        # Strategic
        messages = [{"role": "user", "content": "Why should we do this?"}]
        task_type = wrapper._infer_task_type(messages)
        assert task_type == TaskType.STRATEGIC

        # Reactive
        messages = [{"role": "user", "content": "Quick response needed now!"}]
        task_type = wrapper._infer_task_type(messages)
        assert task_type == TaskType.REACTIVE

    @pytest.mark.integration
    def test_create_completion(self):
        """Test creating completion (requires running servers)"""
        wrapper = create_offline_client()

        messages = [
            {"role": "user", "content": "Say hello"}
        ]

        try:
            response = wrapper.create(
                messages=messages,
                temperature=0.7,
                max_tokens=32
            )

            assert "choices" in response

        except RuntimeError as e:
            pytest.skip(f"Server not available: {e}")


class TestSTEVE1OfflineAdapter:
    """Test STEVE-1 offline adapter"""

    def test_initialization(self):
        """Test adapter initialization"""
        adapter = STEVE1OfflineAdapter()

        assert adapter.router is not None
        assert adapter.step_count == 0
        assert adapter.current_goal is None
        assert adapter.current_plan == []

    def test_plan_parsing(self):
        """Test plan text parsing"""
        adapter = STEVE1OfflineAdapter()

        plan_text = """
        1. Gather wood from trees
        2. Craft wooden planks
        3. Build crafting table
        """

        steps = adapter._parse_plan(plan_text)

        assert len(steps) == 3
        assert "Gather wood" in steps[0]
        assert "Craft wooden planks" in steps[1]
        assert "Build crafting table" in steps[2]

    def test_emergency_detection(self):
        """Test emergency situation detection"""
        adapter = STEVE1OfflineAdapter()

        # Low health - emergency
        context = GameContext(
            inventory={},
            health=2.0,
            hunger=10.0,
            position=(0, 0, 0),
            nearby_entities=[],
            time_of_day="day",
            biome="plains"
        )

        assert adapter._is_emergency({}, context) is True

        # Dangerous entities - emergency
        context.health = 20.0
        context.nearby_entities = ["zombie", "creeper"]

        assert adapter._is_emergency({}, context) is True

        # Safe - not emergency
        context.nearby_entities = ["cow", "pig"]

        assert adapter._is_emergency({}, context) is False

    def test_metrics(self):
        """Test metrics collection"""
        adapter = STEVE1OfflineAdapter()

        metrics = adapter.get_metrics()

        assert "adapter" in metrics
        assert "router" in metrics
        assert "total_steps" in metrics["adapter"]
        assert "plan_steps" in metrics["adapter"]

    def test_reset(self):
        """Test adapter reset"""
        adapter = STEVE1OfflineAdapter()

        # Simulate some state
        adapter.step_count = 100
        adapter.current_goal = "test goal"
        adapter.current_plan = ["step 1", "step 2"]

        # Reset
        adapter.reset()

        assert adapter.step_count == 0
        assert adapter.current_goal is None
        assert adapter.current_plan == []


class TestSmartCache:
    """Test smart cache"""

    def test_cache_operations(self):
        """Test cache set/get operations"""
        cache = SmartCache(max_size=10, ttl=60)

        messages = [{"role": "user", "content": "test"}]
        response = {"choices": [{"message": {"content": "response"}}]}

        # Initially empty
        assert cache.get(messages) is None

        # Set and get
        cache.set(messages, response)
        cached = cache.get(messages)

        assert cached is not None
        assert cached == response

    def test_cache_expiration(self):
        """Test cache TTL expiration"""
        cache = SmartCache(max_size=10, ttl=1)  # 1 second TTL

        messages = [{"role": "user", "content": "test"}]
        response = {"choices": []}

        cache.set(messages, response)

        # Should be available immediately
        assert cache.get(messages) is not None

        # Wait for expiration
        time.sleep(1.5)

        # Should be expired
        assert cache.get(messages) is None

    def test_cache_eviction(self):
        """Test LRU eviction"""
        cache = SmartCache(max_size=2, ttl=60)

        msg1 = [{"role": "user", "content": "1"}]
        msg2 = [{"role": "user", "content": "2"}]
        msg3 = [{"role": "user", "content": "3"}]

        cache.set(msg1, {"data": "1"})
        cache.set(msg2, {"data": "2"})

        # Cache is full (2/2)
        assert cache.get(msg1) is not None
        assert cache.get(msg2) is not None

        # Adding third item should evict msg1 (LRU)
        cache.set(msg3, {"data": "3"})

        assert cache.get(msg1) is None  # Evicted
        assert cache.get(msg2) is not None
        assert cache.get(msg3) is not None

    def test_cache_stats(self):
        """Test cache statistics"""
        cache = SmartCache()

        messages = [{"role": "user", "content": "test"}]

        # Miss
        cache.get(messages)

        # Set and hit
        cache.set(messages, {"data": "test"})
        cache.get(messages)

        stats = cache.get_stats()

        assert stats["total_requests"] == 2
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 0.5


class TestLatencyOptimizer:
    """Test latency optimizer"""

    def test_adaptive_timeout(self):
        """Test adaptive timeout calculation"""
        optimizer = LatencyOptimizer(base_timeout=5.0)

        # Record some latencies
        for _ in range(10):
            optimizer.record_latency("model1", 1.0)

        # High latency should increase timeout
        for _ in range(5):
            optimizer.record_latency("model1", 10.0)

        timeout = optimizer.get_timeout("model1")

        # Should be higher than base due to high latencies
        assert timeout > 5.0

    def test_stats(self):
        """Test latency statistics"""
        optimizer = LatencyOptimizer()

        optimizer.record_latency("model1", 1.0)
        optimizer.record_latency("model1", 2.0)
        optimizer.record_latency("model1", 3.0)

        stats = optimizer.get_stats()

        assert "model1" in stats
        assert stats["model1"]["mean"] == 2.0
        assert stats["model1"]["min"] == 1.0
        assert stats["model1"]["max"] == 3.0


class TestPerformanceMonitor:
    """Test performance monitor"""

    def test_request_recording(self):
        """Test request metrics recording"""
        monitor = PerformanceMonitor()

        monitor.record_request("model1", 1.0, success=True)
        monitor.record_request("model1", 2.0, success=True)
        monitor.record_request("model2", 0.5, success=False, error="timeout")

        report = monitor.get_report()

        assert report["requests"]["total"] == 3
        assert report["requests"]["success"] == 2
        assert report["requests"]["failed"] == 1
        assert report["success_rate"] == 2/3

    def test_latency_tracking(self):
        """Test latency tracking"""
        monitor = PerformanceMonitor()

        monitor.record_request("model1", 1.0, success=True)
        monitor.record_request("model1", 3.0, success=True)

        report = monitor.get_report()

        assert report["average_latency"] == 2.0
        assert "model1" in report["model_latencies"]
        assert report["model_latencies"]["model1"] == 2.0


# Benchmark tests
@pytest.mark.benchmark
class TestBenchmarks:
    """Benchmark tests for performance"""

    def test_cache_performance(self, benchmark):
        """Benchmark cache operations"""
        cache = SmartCache(max_size=1000)
        messages = [{"role": "user", "content": "test"}]
        response = {"data": "test"}

        def run_cache_ops():
            cache.set(messages, response)
            cache.get(messages)

        benchmark(run_cache_ops)

    def test_router_latency(self, benchmark):
        """Benchmark router overhead (without actual model calls)"""
        router = OfflineModelRouter()

        def generate_key():
            messages = [{"role": "user", "content": "test"}]
            return router._generate_cache_key(messages)

        benchmark(generate_key)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
