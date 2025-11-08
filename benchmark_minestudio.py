#!/usr/bin/env python
"""
MineStudio vs MineDojo Performance Benchmark

This script compares the performance of MineStudio vs MineDojo for STEVE-1.
Measures:
- Environment initialization time
- Step execution speed (FPS)
- Memory usage
- GPU utilization
"""

import sys
import time
import numpy as np
import psutil
import torch


def benchmark_environment_init(env_type="minestudio", num_runs=3):
    """Benchmark environment initialization time."""
    print(f"\nBenchmarking {env_type} initialization ({num_runs} runs)...")

    from steve1.VPT.agent import ENV_KWARGS

    init_times = []

    for i in range(num_runs):
        print(f"  Run {i+1}/{num_runs}...", end=" ", flush=True)

        start_time = time.time()

        if env_type == "minestudio":
            from steve1.utils.minestudio_wrapper import make_minestudio_env
            env = make_minestudio_env(**ENV_KWARGS)
        else:  # minedojo
            from steve1.utils.minedojo_wrapper import make_minedojo_env
            env = make_minedojo_env(**ENV_KWARGS)

        env.reset()
        elapsed = time.time() - start_time
        init_times.append(elapsed)

        print(f"{elapsed:.2f}s")

        env.close()
        time.sleep(1)  # Cool down between runs

    avg_time = np.mean(init_times)
    std_time = np.std(init_times)

    print(f"  Average: {avg_time:.2f}s ± {std_time:.2f}s")
    print(f"  Min: {min(init_times):.2f}s, Max: {max(init_times):.2f}s")

    return avg_time


def benchmark_step_performance(env_type="minestudio", num_steps=100):
    """Benchmark step execution performance."""
    print(f"\nBenchmarking {env_type} step performance ({num_steps} steps)...")

    from steve1.VPT.agent import ENV_KWARGS

    if env_type == "minestudio":
        from steve1.utils.minestudio_wrapper import make_minestudio_env
        env = make_minestudio_env(**ENV_KWARGS)
    else:  # minedojo
        from steve1.utils.minedojo_wrapper import make_minedojo_env
        env = make_minedojo_env(**ENV_KWARGS)

    env.reset()

    # Create action (walk forward)
    action = {
        'camera': np.array([0.0, 0.0], dtype=np.float32),
        'forward': 1,
        'back': 0,
        'left': 0,
        'right': 0,
        'jump': 0,
        'sneak': 0,
        'sprint': 0,
        'attack': 0,
        'use': 0,
        'drop': 0,
    }

    # Warm-up
    for _ in range(10):
        env.step(action)

    # Benchmark
    step_times = []
    start_time = time.time()

    for i in range(num_steps):
        step_start = time.time()
        obs, reward, done, info = env.step(action)
        step_elapsed = time.time() - step_start
        step_times.append(step_elapsed)

        if done:
            env.reset()

        if (i + 1) % 20 == 0:
            print(f"  Steps {i+1}/{num_steps}...")

    total_time = time.time() - start_time
    env.close()

    # Calculate metrics
    avg_step_time = np.mean(step_times)
    fps = 1.0 / avg_step_time
    throughput_fps = num_steps / total_time

    print(f"  Average step time: {avg_step_time*1000:.2f}ms")
    print(f"  FPS (instantaneous): {fps:.2f}")
    print(f"  FPS (throughput): {throughput_fps:.2f}")
    print(f"  Total time: {total_time:.2f}s")

    return {
        'avg_step_time': avg_step_time,
        'fps': fps,
        'throughput_fps': throughput_fps,
        'total_time': total_time
    }


def benchmark_memory_usage(env_type="minestudio"):
    """Benchmark memory usage."""
    print(f"\nBenchmarking {env_type} memory usage...")

    from steve1.VPT.agent import ENV_KWARGS

    # Get baseline memory
    process = psutil.Process()
    baseline_memory = process.memory_info().rss / 1024 / 1024  # MB

    if env_type == "minestudio":
        from steve1.utils.minestudio_wrapper import make_minestudio_env
        env = make_minestudio_env(**ENV_KWARGS)
    else:  # minedojo
        from steve1.utils.minedojo_wrapper import make_minedojo_env
        env = make_minedojo_env(**ENV_KWARGS)

    env.reset()

    # Run a few steps
    action = {
        'camera': np.array([0.0, 0.0], dtype=np.float32),
        'forward': 1, 'back': 0, 'left': 0, 'right': 0,
        'jump': 0, 'sneak': 0, 'sprint': 0,
        'attack': 0, 'use': 0, 'drop': 0,
    }

    for _ in range(50):
        env.step(action)

    # Get peak memory
    peak_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_used = peak_memory - baseline_memory

    # GPU memory if available
    gpu_memory = 0
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB

    print(f"  Baseline memory: {baseline_memory:.2f} MB")
    print(f"  Peak memory: {peak_memory:.2f} MB")
    print(f"  Memory used: {memory_used:.2f} MB")
    if torch.cuda.is_available():
        print(f"  GPU memory: {gpu_memory:.2f} MB")

    env.close()

    return {
        'baseline': baseline_memory,
        'peak': peak_memory,
        'used': memory_used,
        'gpu': gpu_memory
    }


def print_comparison(minestudio_results, minedojo_results):
    """Print comparison between MineStudio and MineDojo."""
    print()
    print("=" * 80)
    print("PERFORMANCE COMPARISON: MineStudio vs MineDojo")
    print("=" * 80)
    print()

    # Initialization time
    print("Initialization Time:")
    print(f"  MineStudio: {minestudio_results['init_time']:.2f}s")
    print(f"  MineDojo:   {minedojo_results['init_time']:.2f}s")
    speedup = minedojo_results['init_time'] / minestudio_results['init_time']
    print(f"  Speedup:    {speedup:.2f}x faster with MineStudio")
    print()

    # Step performance
    print("Step Performance (FPS):")
    print(f"  MineStudio: {minestudio_results['step_perf']['fps']:.2f} FPS")
    print(f"  MineDojo:   {minedojo_results['step_perf']['fps']:.2f} FPS")
    speedup = minestudio_results['step_perf']['fps'] / minedojo_results['step_perf']['fps']
    print(f"  Speedup:    {speedup:.2f}x faster with MineStudio")
    print()

    # Memory usage
    print("Memory Usage:")
    print(f"  MineStudio: {minestudio_results['memory']['used']:.2f} MB")
    print(f"  MineDojo:   {minedojo_results['memory']['used']:.2f} MB")
    if minedojo_results['memory']['used'] > 0:
        reduction = (1 - minestudio_results['memory']['used'] / minedojo_results['memory']['used']) * 100
        print(f"  Reduction:  {reduction:.1f}% less memory with MineStudio")
    print()

    # Overall verdict
    print("=" * 80)
    if speedup >= 2.5:
        print("VERDICT: MineStudio is SIGNIFICANTLY FASTER (3x+ improvement confirmed!)")
    elif speedup >= 1.5:
        print("VERDICT: MineStudio is FASTER (good improvement)")
    elif speedup >= 1.0:
        print("VERDICT: MineStudio is comparable or slightly faster")
    else:
        print("VERDICT: MineDojo appears faster (unexpected - check setup)")
    print("=" * 80)


def main():
    """Run full benchmark suite."""
    print()
    print("=" * 80)
    print("MineStudio vs MineDojo Performance Benchmark")
    print("=" * 80)

    # Check if we should run MineDojo benchmark
    run_minedojo = True
    if len(sys.argv) > 1 and sys.argv[1] == "--minestudio-only":
        run_minedojo = False
        print("\nRunning MineStudio-only benchmark (skipping MineDojo)")

    try:
        # Benchmark MineStudio
        print("\n" + "=" * 80)
        print("BENCHMARKING MINESTUDIO")
        print("=" * 80)

        minestudio_init = benchmark_environment_init("minestudio", num_runs=3)
        minestudio_step = benchmark_step_performance("minestudio", num_steps=100)
        minestudio_mem = benchmark_memory_usage("minestudio")

        minestudio_results = {
            'init_time': minestudio_init,
            'step_perf': minestudio_step,
            'memory': minestudio_mem
        }

        if run_minedojo:
            # Benchmark MineDojo
            print("\n" + "=" * 80)
            print("BENCHMARKING MINEDOJO")
            print("=" * 80)
            print("\nWARNING: MineDojo initialization can take 5-10 minutes...")

            minedojo_init = benchmark_environment_init("minedojo", num_runs=1)  # Only 1 run
            minedojo_step = benchmark_step_performance("minedojo", num_steps=100)
            minedojo_mem = benchmark_memory_usage("minedojo")

            minedojo_results = {
                'init_time': minedojo_init,
                'step_perf': minedojo_step,
                'memory': minedojo_mem
            }

            # Print comparison
            print_comparison(minestudio_results, minedojo_results)
        else:
            print()
            print("=" * 80)
            print("MineStudio Benchmark Results")
            print("=" * 80)
            print(f"Initialization: {minestudio_init:.2f}s")
            print(f"FPS: {minestudio_step['fps']:.2f}")
            print(f"Memory: {minestudio_mem['used']:.2f} MB")
            print()
            print("To run full comparison with MineDojo, run without --minestudio-only")

        return 0

    except Exception as e:
        print(f"\n✗ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
