#!/usr/bin/env python3
"""
Benchmark script for offline model integration

Measures performance across different configurations and models.
"""

import time
import statistics
from typing import List, Dict
import argparse
from tabulate import tabulate

from steve1.offline_models import (
    OfflineModelRouter,
    create_steve1_offline_agent,
    TaskType
)
from steve1.offline_models.optimization import SmartCache, PerformanceMonitor


class Benchmark:
    """Benchmark suite for offline models"""

    def __init__(self):
        self.results: List[Dict] = []
        self.monitor = PerformanceMonitor()

    def benchmark_model_latency(self, trials: int = 10):
        """Benchmark individual model latencies"""
        print("\n" + "="*60)
        print("Benchmarking Model Latencies")
        print("="*60)

        models = ["nemotron", "hermes", "celeste"]
        messages = [{"role": "user", "content": "What is 2+2?"}]

        for model_name in models:
            print(f"\nTesting {model_name}...")
            router = OfflineModelRouter(primary_model=model_name)

            latencies = []
            for i in range(trials):
                try:
                    start = time.time()
                    router.chat_completion(
                        messages=messages,
                        max_tokens=64,
                        temperature=0.7
                    )
                    latency = time.time() - start
                    latencies.append(latency)

                    if (i + 1) % 5 == 0:
                        print(f"  Trial {i+1}/{trials}: {latency:.3f}s")

                except Exception as e:
                    print(f"  ERROR: {e}")
                    continue

            if latencies:
                self.results.append({
                    "benchmark": "model_latency",
                    "model": model_name,
                    "trials": len(latencies),
                    "mean": statistics.mean(latencies),
                    "median": statistics.median(latencies),
                    "stdev": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                    "min": min(latencies),
                    "max": max(latencies)
                })

    def benchmark_cache_performance(self, trials: int = 100):
        """Benchmark cache hit rates and performance"""
        print("\n" + "="*60)
        print("Benchmarking Cache Performance")
        print("="*60)

        router = OfflineModelRouter(enable_caching=True, cache_ttl=300)

        # Test with repeated messages
        messages_pool = [
            [{"role": "user", "content": f"Question {i}"}]
            for i in range(10)
        ]

        print(f"\nRunning {trials} requests with 10 unique messages...")

        start_time = time.time()
        for i in range(trials):
            messages = messages_pool[i % len(messages_pool)]
            try:
                router.chat_completion(
                    messages=messages,
                    max_tokens=64
                )
            except Exception:
                continue

        total_time = time.time() - start_time

        metrics = router.get_metrics()

        self.results.append({
            "benchmark": "cache_performance",
            "trials": trials,
            "total_time": total_time,
            "avg_time_per_request": total_time / trials,
            "cache_hit_rate": metrics.get("cache_hit_rate", 0),
            "cache_hits": metrics.get("cache_hits", 0),
            "total_requests": metrics.get("total_requests", 0)
        })

        print(f"\nResults:")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Avg per request: {total_time/trials:.3f}s")
        print(f"  Cache hit rate: {metrics.get('cache_hit_rate', 0):.2%}")

    def benchmark_routing_overhead(self, trials: int = 1000):
        """Benchmark routing overhead (without actual model calls)"""
        print("\n" + "="*60)
        print("Benchmarking Routing Overhead")
        print("="*60)

        router = OfflineModelRouter()
        messages = [{"role": "user", "content": "test"}]

        print(f"\nGenerating {trials} cache keys...")

        start = time.time()
        for _ in range(trials):
            router._generate_cache_key(messages)
        elapsed = time.time() - start

        self.results.append({
            "benchmark": "routing_overhead",
            "trials": trials,
            "total_time": elapsed,
            "avg_time": elapsed / trials,
            "ops_per_second": trials / elapsed
        })

        print(f"\nResults:")
        print(f"  Total time: {elapsed:.4f}s")
        print(f"  Avg time: {elapsed/trials*1000:.4f}ms")
        print(f"  Ops/sec: {trials/elapsed:.0f}")

    def benchmark_adapter_overhead(self, trials: int = 100):
        """Benchmark adapter decision-making overhead"""
        print("\n" + "="*60)
        print("Benchmarking Adapter Overhead")
        print("="*60)

        adapter = create_steve1_offline_agent(
            enable_strategic=True,
            strategic_interval=50
        )

        obs = {"pov": None}
        goal = "test goal"

        print(f"\nRunning {trials} decision cycles...")

        latencies = []
        for i in range(trials):
            start = time.time()
            try:
                adapter.decide_action(
                    observation=obs,
                    goal_text=goal
                )
                latencies.append(time.time() - start)
            except Exception:
                continue

            if (i + 1) % 25 == 0:
                print(f"  Progress: {i+1}/{trials}")

        if latencies:
            self.results.append({
                "benchmark": "adapter_overhead",
                "trials": len(latencies),
                "mean": statistics.mean(latencies),
                "median": statistics.median(latencies),
                "min": min(latencies),
                "max": max(latencies)
            })

            print(f"\nResults:")
            print(f"  Mean latency: {statistics.mean(latencies):.3f}s")
            print(f"  Median latency: {statistics.median(latencies):.3f}s")

    def benchmark_concurrent_requests(self, concurrent: int = 5, trials: int = 20):
        """Benchmark concurrent request handling"""
        print("\n" + "="*60)
        print(f"Benchmarking Concurrent Requests ({concurrent} concurrent)")
        print("="*60)

        import concurrent.futures

        router = OfflineModelRouter(enable_caching=False)
        messages = [{"role": "user", "content": "Quick response"}]

        def make_request():
            try:
                start = time.time()
                router.chat_completion(
                    messages=messages,
                    max_tokens=32
                )
                return time.time() - start
            except Exception as e:
                return None

        print(f"\nRunning {trials} batches of {concurrent} concurrent requests...")

        all_latencies = []
        batch_times = []

        for i in range(trials):
            batch_start = time.time()

            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent) as executor:
                futures = [executor.submit(make_request) for _ in range(concurrent)]
                latencies = [f.result() for f in futures if f.result() is not None]

            batch_time = time.time() - batch_start
            batch_times.append(batch_time)
            all_latencies.extend(latencies)

            if (i + 1) % 5 == 0:
                print(f"  Batch {i+1}/{trials}: {batch_time:.2f}s")

        if all_latencies:
            self.results.append({
                "benchmark": "concurrent_requests",
                "concurrent": concurrent,
                "trials": trials,
                "mean_latency": statistics.mean(all_latencies),
                "mean_batch_time": statistics.mean(batch_times),
                "throughput": len(all_latencies) / sum(batch_times)
            })

            print(f"\nResults:")
            print(f"  Mean request latency: {statistics.mean(all_latencies):.3f}s")
            print(f"  Mean batch time: {statistics.mean(batch_times):.3f}s")
            print(f"  Throughput: {len(all_latencies)/sum(batch_times):.2f} req/s")

    def print_summary(self):
        """Print benchmark summary"""
        print("\n" + "="*60)
        print("BENCHMARK SUMMARY")
        print("="*60 + "\n")

        # Model latencies
        model_results = [r for r in self.results if r["benchmark"] == "model_latency"]
        if model_results:
            print("Model Latencies:")
            table_data = [
                [
                    r["model"],
                    f"{r['mean']:.3f}s",
                    f"{r['median']:.3f}s",
                    f"{r['min']:.3f}s",
                    f"{r['max']:.3f}s",
                    f"{r['stdev']:.3f}s"
                ]
                for r in model_results
            ]
            print(tabulate(
                table_data,
                headers=["Model", "Mean", "Median", "Min", "Max", "StdDev"],
                tablefmt="grid"
            ))

        # Cache performance
        cache_results = [r for r in self.results if r["benchmark"] == "cache_performance"]
        if cache_results:
            print("\nCache Performance:")
            for r in cache_results:
                print(f"  Hit Rate: {r['cache_hit_rate']:.2%}")
                print(f"  Avg Time/Request: {r['avg_time_per_request']:.3f}s")
                print(f"  Cache Hits: {r['cache_hits']}/{r['total_requests']}")

        # Routing overhead
        routing_results = [r for r in self.results if r["benchmark"] == "routing_overhead"]
        if routing_results:
            print("\nRouting Overhead:")
            for r in routing_results:
                print(f"  Avg Time: {r['avg_time']*1000:.4f}ms")
                print(f"  Ops/Second: {r['ops_per_second']:.0f}")

        # Adapter overhead
        adapter_results = [r for r in self.results if r["benchmark"] == "adapter_overhead"]
        if adapter_results:
            print("\nAdapter Overhead:")
            for r in adapter_results:
                print(f"  Mean: {r['mean']:.3f}s")
                print(f"  Median: {r['median']:.3f}s")
                print(f"  Range: {r['min']:.3f}s - {r['max']:.3f}s")

        # Concurrent requests
        concurrent_results = [r for r in self.results if r["benchmark"] == "concurrent_requests"]
        if concurrent_results:
            print("\nConcurrent Request Handling:")
            for r in concurrent_results:
                print(f"  Concurrent: {r['concurrent']}")
                print(f"  Mean Latency: {r['mean_latency']:.3f}s")
                print(f"  Throughput: {r['throughput']:.2f} req/s")

        print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark offline models")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=["latency", "cache", "routing", "adapter", "concurrent", "all"],
        default=["all"],
        help="Benchmarks to run"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="Number of trials per benchmark"
    )

    args = parser.parse_args()

    benchmark = Benchmark()

    benchmarks_to_run = args.benchmarks
    if "all" in benchmarks_to_run:
        benchmarks_to_run = ["latency", "cache", "routing", "adapter", "concurrent"]

    if "latency" in benchmarks_to_run:
        benchmark.benchmark_model_latency(trials=args.trials)

    if "cache" in benchmarks_to_run:
        benchmark.benchmark_cache_performance(trials=max(args.trials, 50))

    if "routing" in benchmarks_to_run:
        benchmark.benchmark_routing_overhead(trials=max(args.trials, 100))

    if "adapter" in benchmarks_to_run:
        benchmark.benchmark_adapter_overhead(trials=args.trials)

    if "concurrent" in benchmarks_to_run:
        benchmark.benchmark_concurrent_requests(trials=args.trials)

    benchmark.print_summary()


if __name__ == "__main__":
    try:
        import tabulate
    except ImportError:
        print("Installing tabulate for pretty tables...")
        import subprocess
        subprocess.check_call(["pip", "install", "tabulate"])

    main()
